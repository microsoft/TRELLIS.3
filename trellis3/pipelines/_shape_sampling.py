"""Shared direct-field Euler, local/crop attention and camera algorithms."""
from __future__ import annotations
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
import hashlib
import itertools
import math
import operator
from pathlib import Path
import threading
from types import MethodType, SimpleNamespace
import weakref
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from .multimodal_conditioning import MultimodalConditioner as _SequenceConditioner

_MODEL_LOCKS = weakref.WeakKeyDictionary()
_REGISTRY_LOCK = threading.Lock()
_RNG_LOCK = threading.RLock()

@dataclass(frozen=True)
class PreparedShapeImages:
    """One sample, ALL ordered views (including appearance), stored on CPU.

    ``originals`` contain untouched source RGB pixels; files are decoded in
    EXIF display orientation, PIL inputs are used as given. ``tensors`` are canonical
    alpha-composited CHW float32 conditions. ``condition_to_source`` maps pixel
    centres of each condition image to its original image (3x3 float64 affine).
    ``original_alphas`` retain input/RMBG masks for compositing region crops.
    Do not mutate the images/tensors after preparation; crop sampling checks
    their pixel hashes before using them.
    """

    originals: tuple[Image.Image, ...]
    images: tuple[Image.Image, ...]
    tensors: tuple[torch.Tensor, ...]
    condition_to_source: tuple[np.ndarray, ...]
    metadata: tuple[dict, ...]
    original_alphas: tuple[Image.Image | None, ...] = ()


def _unwrap(module):
    while hasattr(module, "_checkpoint_wrapped_module"):
        module = module._checkpoint_wrapped_module
    return module


def _positive(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    value = operator.index(value)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _pixel_hash(image):
    return hashlib.sha256(np.asarray(image.convert("RGB")).tobytes()).hexdigest()


def _tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().reshape(-1).contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def _signature(tensor):
    # Inference tensors do not have a version counter. Pointer/shape plus a
    # retained coordinate reference is sufficient for our immutable stage grid.
    try:
        version = tensor._version
    except RuntimeError:
        version = None
    return tensor.data_ptr(), tuple(tensor.shape), version, str(tensor.device)


@contextmanager
def _isolated_rng(device, seed=None):
    """Preserve CPU/selected-CUDA and NumPy RNG, never seed another GPU."""
    device = torch.device(device)
    devices = []
    if device.type == "cuda":
        devices = [device.index if device.index is not None else torch.cuda.current_device()]
    with _RNG_LOCK:
        state = np.random.get_state()
        try:
            with torch.random.fork_rng(devices=devices):
                if seed is not None:
                    # torch.manual_seed also seeds other devices; avoid it here.
                    torch.random.default_generator.manual_seed(int(seed))
                    if devices:
                        torch.cuda.default_generators[devices[0]].manual_seed(int(seed))
                    np.random.seed(int(seed) % (2**32))
                yield
        finally:
            np.random.set_state(state)


def _open_image(path):
    """Decode a file in display orientation: apply EXIF orientation as viewers do."""
    with Image.open(path) as opened:
        image = opened.copy()
    try:
        return ImageOps.exif_transpose(image)
    except Exception:
        # Unreadable EXIF must not reject pixels that decoded; keep them as stored.
        return image


def _canonical_image(image, size):
    """Historical nonzero-alpha square crop, LANCZOS then alpha composition."""
    rgba = image.convert("RGBA")
    nonzero = np.asarray(rgba.getchannel("A")).nonzero()
    bbox = ([nonzero[1].min(), nonzero[0].min(), nonzero[1].max(), nonzero[0].max()]
            if len(nonzero[0]) else [0, 0, rgba.width - 1, rgba.height - 1])
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    half = max(max(bbox[2] - bbox[0], bbox[3] - bbox[1]) / 2, 1.0)
    box = [int(cx - half), int(cy - half), int(cx + half), int(cy + half)]
    rgba = rgba.crop(box).resize((size, size), Image.Resampling.LANCZOS)
    alpha = torch.tensor(np.array(rgba.getchannel("A"))).float() / 255.0
    rgb = torch.tensor(np.array(rgba.convert("RGB"))).permute(2, 0, 1).float() / 255.0
    tensor = rgb * alpha.unsqueeze(0)
    affine = np.eye(3, dtype=np.float64)
    for axis in (0, 1):
        step = (box[axis + 2] - box[axis]) / size
        affine[axis, axis] = step
        affine[axis, 2] = box[axis] + .5 * step - .5
    return tensor, affine, box


def _normalize_rembg(source, rembg, *, return_alpha=False):
    """Historical <=1024 resize and >.8-alpha RMBG crop, including PIL rounding."""
    if rembg is False and source.mode != "RGBA":
        raise ValueError("Offline rembg requires a prepared RGBA image")
    has_alpha = source.mode == "RGBA" and not np.all(np.asarray(source)[:, :, 3] == 255)
    scale = min(1, 1024 / max(source.size))
    resized = (source.resize((int(source.width * scale), int(source.height * scale)), Image.Resampling.LANCZOS)
               if scale < 1 else source.copy())
    rgba = resized if has_alpha or rembg is False else rembg(resized.convert("RGB"))
    if not isinstance(rgba, Image.Image) or rgba.mode != "RGBA" or rgba.size != resized.size:
        raise ValueError("rembg must return an RGBA PIL image at its input size")
    indices = np.argwhere(np.asarray(rgba)[:, :, 3] > .8 * 255)
    if not len(indices):
        raise ValueError("Empty foreground: cannot establish original-image transform")
    lo, hi = indices.min(0), indices.max(0)
    cx, cy = (lo[1] + hi[1]) / 2, (lo[0] + hi[0]) / 2
    side = int(max(hi - lo))
    box = tuple(round(v) for v in (cx - side // 2, cy - side // 2, cx + side // 2, cy + side // 2))
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("Degenerate foreground crop")
    pixels = np.asarray(rgba.crop(box)).astype(np.float32) / 255
    normalized = Image.fromarray((pixels[:, :, :3] * pixels[:, :, 3:] * 255).astype(np.uint8))
    affine = np.eye(3, dtype=np.float64)
    for axis in (0, 1):
        ratio = source.size[axis] / resized.size[axis]
        affine[axis, axis] = ratio
        affine[axis, 2] = ratio * (box[axis] + .5) - .5
    result = (normalized, affine, {"resized_size": resized.size, "rmbg_crop_box": box})
    if return_alpha:
        alpha = (source.getchannel("A") if has_alpha else
                 rgba.getchannel("A").resize(source.size, Image.Resampling.BILINEAR))
        return (*result, alpha)
    return result


def _dense_coords(latent_resolution, device):
    axis = torch.arange(latent_resolution, device=device)
    xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3).int()
    return torch.cat((torch.zeros((len(xyz), 1), device=device, dtype=torch.int32), xyz), 1).contiguous()


def _unnormalize(features, normalization):
    if normalization is None:
        return features
    mean = torch.as_tensor(normalization["mean"], device=features.device, dtype=features.dtype)
    std = torch.as_tensor(normalization["std"], device=features.device, dtype=features.dtype)
    return (features.reshape(len(features), -1, 4) * std + mean).reshape_as(features)


def _sphere_distance(sphere, trunc_voxels):
    direction = sphere[..., :3]
    sin_theta = direction.norm(dim=-1)
    theta = torch.atan2(sin_theta, sphere[..., 3])
    inverse_arg = torch.atanh((theta / torch.pi).clamp(min=0.0, max=0.999999))
    distance = inverse_arg.clamp(min=0.0, max=3.0)
    for _ in range(8):
        distance = distance - (distance + 2.0 * distance ** 3 - inverse_arg) / (1.0 + 6.0 * distance ** 2)
    return distance * float(trunc_voxels)


def _select_target_band(positions, latent_resolution, band_width, *, allow_empty_fallback=True):
    if positions.ndim != 2 or positions.shape[1] != 3 or not len(positions):
        raise ValueError("Nonempty [N,3] surface positions required")
    _positive(band_width, "band_width")
    radius = band_width // 2
    axis = torch.arange(-radius, radius + 1, device=positions.device, dtype=torch.long)
    offsets = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    selected = []
    chunk_size = max(1, 1_000_000 // len(offsets))
    for start in range(0, len(positions), chunk_size):
        point = positions[start:start + chunk_size]
        candidates = torch.floor(point).long()[:, None, :] + offsets[None]
        in_bounds = ((candidates >= 0) & (candidates < latent_resolution)).all(-1)
        distance = (candidates.to(point.dtype) + .5 - point[:, None, :]).abs().amax(-1)
        keep = in_bounds & (distance < .5 * float(band_width))
        if keep.any():
            selected.append(candidates[keep].unique(dim=0))
    if selected:
        return torch.cat(selected).unique(dim=0)
    if not allow_empty_fallback:
        raise ValueError("Surface endpoints have no active-band support inside the target grid")
    nearest = torch.floor(positions).long().clamp(0, latent_resolution - 1)
    distance = (nearest.to(positions.dtype) + .5 - positions).abs().amax(-1)
    return nearest[distance.argmin().reshape(1)]


@torch.no_grad()
def _refine_coords(samples, resolution, latent_resolution, target_latent_resolution,
                   band_width, normalization, trunc_voxels):
    """Exact active-band projection from the direct-vecfield cascade (one sample)."""
    if target_latent_resolution <= latent_resolution:
        raise ValueError("Refinement must increase latent resolution")
    if not band_width:
        return _dense_coords(target_latent_resolution, samples.coords.device)
    return _project_field_coords(samples, resolution, latent_resolution, target_latent_resolution,
                                 band_width, normalization, trunc_voxels)


@torch.no_grad()
def _field_surface_endpoints(samples, resolution, latent_resolution, normalization, trunc_voxels, *,
                             allow_empty_fallback=True, allow_empty=False):
    """Recover canonical near-surface endpoints in source voxel coordinates."""
    block = resolution // latent_resolution
    sphere = _unnormalize(samples.feats.float(), normalization).reshape(-1, block, block, block, 4)
    distance = _sphere_distance(sphere, trunc_voxels)
    direction = sphere[..., :3] / sphere[..., :3].norm(dim=-1).unsqueeze(-1).clamp(min=1e-8)
    vectors = direction * distance.unsqueeze(-1)
    indices = []
    for start in range(0, len(vectors), 256):
        d = distance[start:start + 256].unsqueeze(1)
        unit = direction[start:start + 256].permute(0, 4, 1, 2, 3)
        delta = unit.abs().sum(1, keepdim=True).clamp(min=.5) * .5
        pooled = F.max_pool3d(d, 3, stride=1, padding=1)
        mask = ((d < delta * 1.1) & (pooled < 2.7)).squeeze(1)
        chunk = torch.nonzero(mask, as_tuple=False)
        if chunk.numel():
            chunk[:, 0] += start
            indices.append(chunk)
    if indices:
        surface = torch.cat(indices)
    else:
        if allow_empty and bool((distance >= 1.).all()):
            return vectors.new_empty((0, 3))
        if not allow_empty_fallback:
            raise ValueError("Source vecfield has no surface candidates for active-band selection")
        # Preserve the canonical nearest-64 fallback for an empty surface mask.
        flat = distance.reshape(-1)
        nearest = flat.topk(min(64, flat.numel()), largest=False).indices
        local = nearest % (block**3)
        surface = torch.stack((nearest // (block**3), local // (block**2),
                               local // block % block, local % block), 1)
    block_ids = surface[:, 0]
    centres = samples.coords[block_ids, 1:].to(vectors.dtype) * block + surface[:, 1:].to(vectors.dtype) + .5
    return centres + vectors[block_ids, surface[:, 1], surface[:, 2], surface[:, 3]]


@torch.no_grad()
def _project_field_coords(samples, resolution, latent_resolution, target_latent_resolution,
                          band_width, normalization, trunc_voxels, *, allow_empty_fallback=True,
                          allow_empty=False):
    """Project vecfield surface endpoints to a same- or higher-resolution band."""
    if target_latent_resolution < latent_resolution:
        raise ValueError("Field projection cannot lower latent resolution")
    _positive(band_width, "band_width")
    endpoints = _field_surface_endpoints(
        samples, resolution, latent_resolution, normalization, trunc_voxels,
        allow_empty_fallback=allow_empty_fallback, allow_empty=allow_empty)
    if not len(endpoints):
        return samples.coords.new_empty((0, 4), dtype=torch.int32)
    target = endpoints * float(target_latent_resolution) / float(resolution)
    xyz = _select_target_band(target, target_latent_resolution, band_width,
                              allow_empty_fallback=allow_empty_fallback)
    coords = torch.cat((torch.zeros((len(xyz), 1), device=xyz.device, dtype=torch.long), xyz), 1)
    key = ((coords[:, 0] * target_latent_resolution + coords[:, 1]) * target_latent_resolution + coords[:, 2]) * target_latent_resolution + coords[:, 3]
    return coords[key.argsort()].int().contiguous()


def _build_image_patch_layout(condition, *, dino_pack_size):
    if len(condition) != 1 or condition[0] is None:
        raise ValueError("Attention diagnostics require one conditioned sample")
    sample = condition[0]
    entries = sample.get("dino_metadata", [])
    metadata = getattr(sample["dino_context"], "_trellis_cond_meta", None)
    if entries:
        grids = {tuple(item["grid_size"]) for item in entries}
        prefixes = {int(item.get("prefix_tokens", 0)) for item in entries}
        if len(grids) != 1 or len(prefixes) != 1:
            raise ValueError("Camera diagnostics require equally sized prepared image grids")
        metadata = {
            "grid_size": next(iter(grids)),
            "prefix_tokens": next(iter(prefixes)),
            "num_images": len(entries),
        }
    if metadata is None or "grid_size" not in metadata:
        raise ValueError("DINO grid metadata unavailable")
    raw_h, raw_w = map(int, metadata["grid_size"])
    prefix = int(metadata.get("prefix_tokens", 0))
    num_images = int(metadata.get("num_images", 1))
    pack = int(dino_pack_size)
    if pack < 1 or raw_h % pack or raw_w % pack or min(raw_h, raw_w, num_images) <= 0:
        raise ValueError("DINO grid incompatible with packing")
    if len(sample["dino_context"]) != num_images * (prefix + raw_h * raw_w):
        raise ValueError("DINO metadata and token count disagree")
    h, w = raw_h // pack, raw_w // pack
    offset = len(sample["mllm_context"])
    keys, images, rows, columns = [], [], [], []
    for image in range(num_images):
        start = offset + image * (prefix + h * w) + prefix
        keys.extend(range(start, start + h * w))
        images.extend([image] * (h * w))
        rows.extend(row for row in range(h) for _ in range(w))
        columns.extend(col for _ in range(h) for col in range(w))
    return {"key_indices": torch.tensor(keys, dtype=torch.long),
            "image_indices": torch.tensor(images, dtype=torch.long),
            "rows": torch.tensor(rows, dtype=torch.long), "columns": torch.tensor(columns, dtype=torch.long),
            "grid_size": (h, w), "num_images": num_images,
            "semantic_token_count": offset + num_images * (prefix + h * w)}


class _AttentionCapture:
    """Bounded softmax diagnostics; never retain QKV or a full attention matrix."""

    def __init__(self, block, semantic_keys, image_key_indices, query_chunk_size=32):
        self.block = _unwrap(block)
        if not getattr(self.block, "use_gated_attention", False):
            raise ValueError("Selected layer must have gated attention")
        self.chunk = _positive(query_chunk_size, "query_chunk_size")
        self.keys = semantic_keys
        self.indices = image_key_indices.to(semantic_keys.device)
        self.values, self.handles = {}, []

    def _self(self, module, inputs, output):
        heads, channels = self.block.num_heads, self.block.channels
        if output.ndim != 2 or output.shape[1] != 3 * channels + heads:
            raise RuntimeError("Unexpected gated QKV shape")
        self.values["self_gate_strength"] = torch.sigmoid(output[:, -heads:].float()).mean(-1).cpu()

    def _cross(self, module, inputs, output):
        heads, dim, channels = self.block.num_heads, self.block.head_dim, self.block.channels
        if output.ndim != 2 or output.shape[1] != channels + heads:
            raise RuntimeError("Unexpected gated cross-query shape")
        query, gates = output.split([channels, heads], -1)
        query = self.block.cross_q_rms_norm(query.reshape(len(query), heads, dim))
        self.values["cross_gate_strength"] = torch.sigmoid(gates.float()).mean(-1).cpu()
        keys = self.keys.float()
        strengths, maxima, indices = [], [], []
        for start in range(0, len(query), self.chunk):
            logits = torch.einsum("qhd,khd->qhk", query[start:start + self.chunk].float(), keys) * dim**-.5
            normalizer = torch.logsumexp(logits, -1, keepdim=True)
            probabilities = torch.exp(logits.index_select(-1, self.indices) - normalizer).mean(1)
            maximum, index = probabilities.max(-1)
            strengths.append(probabilities.sum(-1).cpu())
            maxima.append(maximum.cpu())
            indices.append(index.int().cpu())
        self.values.update(image_attention_strength=torch.cat(strengths), image_attention_max=torch.cat(maxima),
                           image_patch_argmax=torch.cat(indices))

    def __enter__(self):
        try:
            self.handles.append(self.block.self_to_qkv.register_forward_hook(self._self))
            self.handles.append(self.block.cross_to_q.register_forward_hook(self._cross))
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.keys = None

    def result(self, count):
        if len(self.values) != 5 or any(value.shape != (count,) for value in self.values.values()):
            raise RuntimeError("Attention statistics missing or mismatched with token count")
        return dict(self.values)


def _select_pnp_points(diagnostics, *, image_index, image_size, max_points=256):
    if max_points < 6:
        raise ValueError("At least six PnP points required")
    coords = torch.as_tensor(diagnostics["coords"]).long().cpu()[:, -3:]
    layout = diagnostics["image_patch_layout"]
    patch = torch.as_tensor(diagnostics["image_patch_argmax"]).long().cpu()
    mass = torch.as_tensor(diagnostics["image_attention_strength"]).float().cpu()
    maximum = torch.as_tensor(diagnostics["image_attention_max"]).float().cpu()
    images = torch.as_tensor(layout["image_indices"]).long().cpu()[patch]
    rows = torch.as_tensor(layout["rows"]).long().cpu()[patch]
    columns = torch.as_tensor(layout["columns"]).long().cpu()[patch]
    h, w = map(int, layout["grid_size"])
    if not 0 <= image_index < layout["num_images"] or len(coords) != len(patch):
        raise ValueError("Image index or diagnostic coordinate count is invalid")
    candidates = torch.nonzero(images == image_index, as_tuple=False).flatten()
    if candidates.numel() < 6:
        raise ValueError(f"Only {len(candidates)} voxels select image {image_index}")
    onehot = maximum / mass.clamp_min(1e-12)
    combined = mass * onehot
    threshold, filtered = 0., candidates
    for quantile in (.75, .50, .25, 0.):
        current = candidates[(mass[candidates] >= torch.quantile(mass[candidates], quantile)) &
                             (onehot[candidates] >= torch.quantile(onehot[candidates], quantile))]
        if torch.unique(patch[current]).numel() >= 6:
            threshold, filtered = quantile, current
            break
    best = {}
    for index in filtered.tolist():
        key = int(patch[index])
        if key not in best or combined[index] > combined[best[key]]:
            best[key] = index
    unique = torch.tensor(list(best.values()), dtype=torch.long)
    if len(unique) < 6:
        raise ValueError("Attention correspondences collapse to fewer than six distinct patches")
    uv = torch.stack(((columns[unique].float() + .5) / w, (rows[unique].float() + .5) / h), -1)
    score = combined[unique]
    score = (score - score.min()) / (score.max() - score.min()).clamp_min(1e-12)
    selected = [int(score.argmax())]
    while len(selected) < min(max_points, len(unique)):
        distances = torch.cdist(uv, uv[torch.tensor(selected)]).amin(1)
        merit = distances * (.25 + .75 * score)
        merit[torch.tensor(selected)] = -1
        index = int(merit.argmax())
        if merit[index] <= 0:
            break
        selected.append(index)
    indices = unique[torch.tensor(selected)]
    width, height = image_size
    return {"object_points": ((coords[indices].float() + .5) / int(diagnostics["latent_resolution"]) - .5).numpy().astype(np.float64),
            "image_points": torch.stack(((columns[indices].float() + .5) * width / w - .5,
                                          (rows[indices].float() + .5) * height / h - .5), -1).numpy().astype(np.float64),
            "voxel_indices": indices.numpy(), "image_mass": mass[indices].numpy(), "onehotness": onehot[indices].numpy(),
            "patch_rows": rows[indices].numpy(), "patch_columns": columns[indices].numpy(), "grid_size": (h, w),
            "candidate_count": len(candidates), "distinct_patch_count": len(unique),
            "selected_count": len(indices), "threshold_quantile": threshold}


def _estimate_camera(object_points, image_points, *, image_size, patch_size):
    """OpenCV RANSAC + LM, then SciPy finite-difference robust focal refinement."""
    import cv2
    from scipy.optimize import least_squares
    points = np.ascontiguousarray(object_points, dtype=np.float64)
    pixels = np.ascontiguousarray(image_points, dtype=np.float64)
    if points.ndim != 2 or pixels.ndim != 2 or points.shape != (len(pixels), 3) or pixels.shape[1] != 2 or len(points) < 6:
        raise ValueError("PnP requires at least six [N,3]/[N,2] correspondences")
    if not np.isfinite(points).all() or not np.isfinite(pixels).all():
        raise ValueError("PnP points must be finite")
    width, height = map(int, image_size)
    if min(width, height) <= 0 or min(patch_size) <= 0:
        raise ValueError("Positive image and patch sizes required")
    principal = ((width - 1) * .5, (height - 1) * .5)
    threshold = max(3., 1.5 * max(map(float, patch_size)))

    def matrix(focal):
        return np.array([[focal, 0., principal[0]], [0., focal, principal[1]], [0., 0., 1.]], dtype=np.float64)

    best = None
    for fov in (20., 30., 40., 50., 60., 75., 90.):
        focal = .5 * width / np.tan(np.deg2rad(fov) * .5)
        k = matrix(focal)
        success, rotation, translation, inliers = cv2.solvePnPRansac(
            points, pixels, k, None, iterationsCount=2000, reprojectionError=threshold,
            confidence=.999, flags=cv2.SOLVEPNP_EPNP,
        )
        if not success or inliers is None or len(inliers) < 6:
            continue
        indices = inliers[:, 0]
        rotation, translation = cv2.solvePnPRefineLM(points[indices], pixels[indices], k, None, rotation, translation)
        projected = cv2.projectPoints(points, rotation, translation, k, None)[0][:, 0]
        errors = np.linalg.norm(projected - pixels, axis=1)
        key = (-len(indices), float(np.median(errors[indices])))
        if best is None or key < best[0]:
            best = key, (rotation, translation, focal, indices)
    if best is None:
        raise ValueError("PnP RANSAC found no valid camera")
    rotation, translation, focal, fit = best[1]
    min_focal = .5 * width / np.tan(np.deg2rad(110.) * .5)
    max_focal = .5 * width / np.tan(np.deg2rad(12.) * .5)

    def residual(parameters):
        projected = cv2.projectPoints(points[fit], parameters[:3], parameters[3:6], matrix(float(np.exp(parameters[6]))), None)[0][:, 0]
        return (projected - pixels[fit]).reshape(-1)

    optimized = least_squares(residual, np.concatenate((rotation.reshape(3), translation.reshape(3), [np.log(focal)])),
                              bounds=(np.array([-np.inf] * 6 + [np.log(min_focal)]), np.array([np.inf] * 6 + [np.log(max_focal)])),
                              loss="soft_l1", f_scale=max(2., .5 * threshold), max_nfev=500)
    rotation, translation = optimized.x[:3].reshape(3, 1), optimized.x[3:6].reshape(3, 1)
    focal = float(np.exp(optimized.x[6]))
    k = matrix(focal)
    projected = cv2.projectPoints(points, rotation, translation, k, None)[0][:, 0]
    errors = np.linalg.norm(projected - pixels, axis=1)
    median = float(np.median(errors))
    deviation = float(np.median(np.abs(errors - median)))
    inlier_threshold = min(threshold, max(2., median + 3. * 1.4826 * deviation))
    mask = errors <= inlier_threshold
    r = cv2.Rodrigues(rotation)[0]
    extrinsics = np.eye(4, dtype=np.float64)
    extrinsics[:3, :3], extrinsics[:3, 3] = r, translation[:, 0]
    depth = (points @ r.T + translation.reshape(1, 3))[:, 2]
    if float((depth > 0).mean()) < .8 or int(mask.sum()) < 6:
        raise ValueError("Camera is behind the points or has fewer than six final inliers")
    return {"extrinsics": extrinsics, "camera_to_world": np.linalg.inv(extrinsics),
            "intrinsics": np.array([[focal / width, 0., .5], [0., focal / height, .5], [0., 0., 1.]]),
            "camera_matrix_pixels": k, "projected_points": projected, "errors": errors,
            "inlier_mask": mask, "inlier_count": int(mask.sum()),
            "reprojection_rmse": float(np.sqrt(np.mean(errors[mask] ** 2))),
            "reprojection_median": float(np.median(errors[mask])), "focal_pixels": focal,
            "horizontal_fov_degrees": float(np.rad2deg(2. * np.arctan(.5 * width / focal))),
            "ransac_threshold_pixels": threshold, "inlier_threshold_pixels": inlier_threshold}


class _Changes(ExitStack):
    """Restore instance attribute *ownership* as well as bound method values."""

    def replace(self, obj, name, value):
        owned = name in vars(obj)
        previous = vars(obj).get(name)
        setattr(obj, name, value)
        self.callback(setattr, obj, name, previous) if owned else self.callback(delattr, obj, name)

    def handle(self, handle):
        self.callback(handle.remove)

    @staticmethod
    def attention_method(block, name):
        if hasattr(block, "attention_impl"):
            return partial(getattr(block.attention_impl, name), block.attn_backend)
        return getattr(block, name)

    def replace_attention(self, block, name, function):
        if not hasattr(block, "attention_impl"):
            self.replace(block, name, function)
            return
        implementation = SimpleNamespace(**{
            method: getattr(block.attention_impl, method)
            for method in ("varlen_self_attn", "varlen_cross_attn", "windowed_varlen_cross_attn")
        })
        setattr(implementation, name, lambda _backend, *args, **kwargs: function(*args, **kwargs))
        self.replace(block, "attention_impl", implementation)


def _window_attention_batches(layout, batch_size):
    qb, kb = layout.cu_seqlens_q.cpu().tolist(), layout.cu_seqlens_kv.cpu().tolist()
    batches = []
    for start in range(0, len(qb) - 1, batch_size):
        stop = min(start + batch_size, len(qb) - 1)
        batches.append((layout.q_fwd[qb[start]:qb[stop]], layout.kv_fwd[kb[start]:kb[stop]],
                        layout.cu_seqlens_q[start:stop + 1] - qb[start],
                        layout.cu_seqlens_kv[start:stop + 1] - kb[start],
                        max(qb[i + 1] - qb[i] for i in range(start, stop)),
                        max(kb[i + 1] - kb[i] for i in range(start, stop))))
    return batches


def _check_disjoint_attention_query(query, *keys_values):
    """Allow independent storage or disjoint contiguous Q/K/V lanes in packed rows."""
    for other in keys_values:
        if query.untyped_storage().data_ptr() != other.untyped_storage().data_ptr():
            continue
        width = query.shape[-2] * query.shape[-1]
        stride = query.stride(0)
        if (query.shape != other.shape or query.dtype != other.dtype or query.stride() != other.stride()
                or query.stride()[1:] != (query.shape[-1], 1) or stride < width):
            raise ValueError("Reusing attention queries requires disjoint Q/K/V storage")
        q_start, other_start = query.storage_offset() % stride, other.storage_offset() % stride
        if (max(q_start, other_start) < min(q_start + width, other_start + width)
                or max(q_start, other_start) + width > stride):
            raise ValueError("Reusing attention queries would overwrite keys or values")


def _trunk_attention_inputs(x, context=None):
    if context is None:
        return x.coords, x.cum_seqlen, _signature(x.coords)
    from trellis3.modules.sparse import SparseTensor
    if not isinstance(context, SparseTensor) or context.shape[0] != x.shape[0]:
        raise ValueError("Attention context must be a SparseTensor with the target batch size")
    # Match VoxelFlowMMEncoderDecoderModel._pack_joint_trunk_states: targets,
    # then clean context, within each sample (not across the entire batch).
    coords = torch.cat([
        value[layout]
        for target_layout, context_layout in zip(x.layout, context.layout, strict=True)
        for value, layout in ((x.coords, target_layout), (context.coords, context_layout))
    ])
    return coords, x.cum_seqlen + context.cum_seqlen, (_signature(x.coords), _signature(context.coords))


class _LocalAttention(_Changes):
    def __init__(self, model, *, window_size=32, window_batch_size=4, reuse_query_buffer=False):
        super().__init__()
        if window_size <= 0 or window_size % 2 or window_batch_size < 0:
            raise ValueError("An even positive window and nonnegative batch size are required")
        if reuse_query_buffer and not window_batch_size:
            raise ValueError("Query-buffer reuse requires batched local attention")
        self.model, self.window, self.batch = model, int(window_size), int(window_batch_size)
        self.reuse_query_buffer = bool(reuse_query_buffer)
        self.blocks = [_unwrap(block) for block in model.blocks]
        if any(not hasattr(block, "attention_impl") and not hasattr(block, "varlen_self_attn") for block in self.blocks):
            raise ValueError("Model lacks supported trunk attention")
        self.layout, self.key, self.coords, self.batches = None, None, None, []
        self.records = []

    def __enter__(self):
        super().__enter__()
        try:
            for block in self.blocks:
                original = self.attention_method(block, "varlen_self_attn")

                def dispatch(block, q, k, v, cu, maximum, _original=original):
                    self.records[-1]["self_attention_calls"] += 1
                    if self.layout is None:
                        return _original(q, k, v, cu, maximum)
                    if not self.batch:
                        return self.attention_method(block, "windowed_varlen_cross_attn")(q, k, v, self.layout)
                    if self.reuse_query_buffer:
                        _check_disjoint_attention_query(q, k, v)
                    output = q if self.reuse_query_buffer else torch.zeros_like(q)
                    for qi, ki, cq, ck, mq, mk in self.batches:
                        part = self.attention_method(block, "varlen_cross_attn")(q[qi], k[ki], v[ki], cq, ck, mq, mk)
                        output.index_copy_(0, qi, part)
                    return output

                self.replace_attention(block, "varlen_self_attn", MethodType(dispatch, block))
            self.handle(self.model.register_forward_pre_hook(self._before, with_kwargs=True))
            self.callback(self._release)
            return self
        except BaseException:
            self.close()
            raise

    def _release(self):
        self.layout = self.key = self.coords = None
        self.batches.clear()

    def _before(self, model, args, kwargs):
        if model.training or torch.is_grad_enabled():
            raise ValueError("Local attention requires eval/no_grad")
        context = kwargs.get("context", args[4] if len(args) > 4 else None)
        resolutions = kwargs.get("latent_resolution")
        if resolutions is None or len(set(map(int, resolutions))) != 1:
            raise ValueError("Uniform explicit latent_resolution required")
        x = args[0] if args else kwargs["x"]
        joint_coords, joint_cu, signature = _trunk_attention_inputs(x, context)
        resolution = int(resolutions[0]) * model.block_size
        key = resolution, signature
        if key != self.key:
            from trellis3.models.voxel_flow import build_window_cross_attention_layout
            self.layout, self.batches = None, []
            self.coords, self.key = joint_coords, key
            if resolution >= 1024:
                device = next(model.parameters()).device
                cu = joint_cu.to(device=device, dtype=torch.int32)
                coords = joint_coords[:, 1:].to(device)
                self.layout = build_window_cross_attention_layout(
                    coords, cu, coords, cu, window_size=self.window,
                )
                if self.reuse_query_buffer and (self.layout.q_bwd < 0).any():
                    raise ValueError("Query-buffer reuse requires KV support for every self-attention query")
                if self.batch:
                    self.batches = _window_attention_batches(self.layout, self.batch)
            self.records.append({"resolution": resolution, "tokens": len(joint_coords),
                                 "target_tokens": len(x.coords),
                                 "context_tokens": len(context.coords) if context is not None else 0,
                                 "mode": "local_half_halo" if self.layout is not None else "global",
                                 "window_size": self.window, "halo": self.window // 2, "shift": 0,
                                 "window_batch_size": self.batch, "reuse_query_buffer": self.reuse_query_buffer,
                                 "model_calls": 0, "self_attention_calls": 0})
        self.records[-1]["model_calls"] += 1


def _projected_crop_box(origin, *, window_size, latent_resolution, extrinsics,
                        camera_matrix, image_size, padding=0., near=1e-4, outside_policy="error"):
    if window_size <= 0 or latent_resolution <= 0:
        raise ValueError("Positive window and latent resolution required")
    origin = np.asarray(origin, dtype=np.float64)
    bits = np.asarray(list(itertools.product((0, 1), repeat=3)))
    corners = (origin + bits * window_size).clip(0, latent_resolution) / latent_resolution - .5
    return _projected_corners_crop_box(
        corners, extrinsics=extrinsics, camera_matrix=camera_matrix, image_size=image_size,
        padding=padding, near=near, outside_policy=outside_policy,
    )


def _projected_corners_crop_box(corners, *, extrinsics, camera_matrix, image_size,
                                padding=0., near=1e-4, outside_policy="error"):
    if (outside_policy not in ("error", "pad") or not math.isfinite(padding) or padding < 0
            or not math.isfinite(near) or near <= 0):
        raise ValueError("Invalid crop policy, padding or near plane")
    corners = np.asarray(corners, dtype=np.float64)
    e, k = np.asarray(extrinsics, dtype=np.float64), np.asarray(camera_matrix, dtype=np.float64)
    if (corners.shape != (8, 3) or e.shape != (4, 4) or k.shape != (3, 3)
            or not all(np.isfinite(value).all() for value in (corners, e, k))):
        raise ValueError("Finite box corners, 4x4 extrinsics and 3x3 pixel intrinsics required")
    if not np.allclose(e[3], (0., 0., 0., 1.)) or not np.allclose(k[2], (0., 0., 1.)):
        raise ValueError("Expected affine world-to-camera and pixel camera matrices")
    if len(image_size) != 2 or min(image_size) <= 0:
        raise ValueError("Positive image dimensions required")
    bits = np.asarray(list(itertools.product((0, 1), repeat=3)))
    camera = corners @ e[:3, :3].T + e[:3, 3]
    visible = [point for point in camera if point[2] >= near]
    for i, a in enumerate(bits):
        for j in range(i + 1, len(bits)):
            if np.abs(a - bits[j]).sum() != 1:
                continue
            p, q = camera[i], camera[j]
            if (p[2] < near) != (q[2] < near):
                visible.append(p + (q - p) * ((near - p[2]) / (q[2] - p[2])))
    if not visible:
        if outside_policy == "pad":
            return (-32, -32, 0, 0), "window_behind_camera_padded"
        raise ValueError("window_behind_camera; no full-image fallback")
    homogeneous = np.asarray(visible) @ k.T
    pixels = homogeneous[:, :2] / homogeneous[:, 2:]
    if not np.isfinite(pixels).all():
        raise ValueError("nonfinite_projection; no full-image fallback")
    width, height = image_size
    left, top = np.maximum(pixels.min(0), (0, 0))
    right, bottom = np.minimum(pixels.max(0), (width, height))
    reason = None
    if right <= left or bottom <= top:
        if outside_policy == "error":
            raise ValueError("window_outside_image; use outside_policy='pad' explicitly to retain a black view")
        lo, hi = pixels.min(0), pixels.max(0)
        side = max(32, math.ceil(max(hi - lo) * (1 + 2 * padding)))
        x, y = [math.floor(v) for v in (lo + hi - side) / 2]
        if lo[0] >= width:
            x = max(x, width)
        elif hi[0] <= 0:
            x = min(x, -side)
        if lo[1] >= height:
            y = max(y, height)
        elif hi[1] <= 0:
            y = min(y, -side)
        reason = "window_outside_image_padded"
    else:
        from trellis3.utils.image_utils import clipped_crop_box
        box = clipped_crop_box((left, top, right, bottom), image_size, padding=padding)
        if max(box[2] - box[0], box[3] - box[1]) > 16384:
            raise ValueError("Projected crop exceeds allocation safety bound")
        return box, None
    if side > 16384:
        raise ValueError("Projected crop exceeds allocation safety bound")
    return (x, y, x + side, y + side), reason


def _window_query_layout(coords, latent_resolution, window_size):
    if coords.ndim != 2 or coords.shape[1] != 4 or not len(coords) or (coords[:, 0] != 0).any():
        raise ValueError("Crop sampling supports one nonempty sample")
    xyz = coords[:, 1:].long()
    if ((xyz < 0) | (xyz >= latent_resolution)).any():
        raise ValueError("Crop coordinates outside latent grid")
    grid = math.ceil(latent_resolution / window_size)
    windows = xyz // window_size
    ids = (windows[:, 0] * grid + windows[:, 1]) * grid + windows[:, 2]
    unique, inverse, counts = torch.unique(ids, sorted=True, return_inverse=True, return_counts=True)
    order = torch.argsort(inverse, stable=True)
    restore = torch.argsort(order)
    cu = torch.cat((counts.new_zeros(1), counts.cumsum(0))).int()
    origins = torch.stack((unique // (grid * grid), unique // grid % grid, unique % grid), 1) * window_size
    return origins, order, restore, cu, int(counts.max())


class _CropAttention(_Changes):
    def __init__(self, toolkit, prepared=None, *, window_size=32, padding=0., outside_policy="error",
                 window_batch_size=0, reuse_query_buffer=False, condition_mode="local",
                 paired_geometry=True):
        super().__init__()
        if condition_mode not in ("local", "global-local"):
            raise ValueError("Crop condition mode must be local or global-local")
        if type(paired_geometry) is not bool:
            raise ValueError("paired_geometry must be a boolean")
        if condition_mode == "global-local" and (
                prepared is None or not prepared.originals or (paired_geometry and len(prepared.originals) % 2)):
            raise ValueError("Global-local crops require ordered appearance/geometry image pairs")
        self.condition_mode, self.paired_geometry = condition_mode, paired_geometry
        if (window_size <= 0 or window_size % 2 or (prepared is not None and window_size != 32)
                or padding < 0 or not math.isfinite(padding) or outside_policy not in ("error", "pad")):
            raise ValueError("Projected crops require window32; encoded windows require an even positive size")
        if window_batch_size < 0 or (reuse_query_buffer and not window_batch_size):
            raise ValueError("Query-buffer reuse requires positive semantic window batching")
        if prepared is not None:
            toolkit._verify_prepared(prepared)
        self.toolkit, self.model, self.images = toolkit, toolkit.model, prepared
        self.window, self.padding, self.outside_policy = window_size, padding, outside_policy
        self.blocks = [_unwrap(block) for block in self.model.blocks]
        if any(not hasattr(block, "attention_impl") and not hasattr(block, "varlen_cross_attn") for block in self.blocks):
            raise ValueError("Model lacks supported semantic attention")
        self.active, self.prepared, self.target = False, False, None
        self.cond_feats, self.coords, self.coord_signature = None, None, None
        self.order = self.restore = self.q_cu = self.kv_cu = None
        self.live_kv, self.records = {}, []
        self.batch, self.reuse_query_buffer = window_batch_size, bool(reuse_query_buffer)
        self.batches = []
        self.positive_calls = self.negative_calls = self.cross_calls = 0

    def __enter__(self):
        super().__enter__()
        try:
            self.handle(self.model.register_forward_pre_hook(self._before, with_kwargs=True))
            for index, block in enumerate(self.blocks):
                original = self.attention_method(block, "varlen_cross_attn")

                def before(block, args, kwargs, _index=index):
                    if self.active:
                        kv = block.cross_to_kv(self.cond_feats).reshape(-1, 2, block.num_heads, block.head_dim)
                        k, v = kv.unbind(1)
                        k = block.cross_k_rms_norm(k)
                        self.live_kv[_index] = k, v
                        kwargs = dict(kwargs, cross_kv=(k, v))
                    return args, kwargs

                def dispatch(block, q, k, v, cq, ck, mq, mk, _index=index, _original=original):
                    live = self.live_kv.get(_index)
                    # Self half-halo attention also calls varlen_cross_attn;
                    # only the actual semantic K/V identities select crops.
                    if self.active and live is not None and k is live[0] and v is live[1]:
                        self.cross_calls += 1
                        if self.batch:
                            if torch.is_grad_enabled():
                                raise ValueError("Batched crop attention is inference-only")
                            # Window queries are disjoint and semantic K/V do not alias Q.
                            if self.reuse_query_buffer and (
                                    q.untyped_storage().data_ptr() == k.untyped_storage().data_ptr()
                                    or q.untyped_storage().data_ptr() == v.untyped_storage().data_ptr()):
                                raise ValueError("Semantic query-buffer reuse would overwrite K/V")
                            output = q if self.reuse_query_buffer else torch.empty_like(q)
                            for indices, start, stop, cq, ck, mq, mk in self.batches:
                                part = _original(q[indices], k[start:stop], v[start:stop], cq, ck, mq, mk)
                                output.index_copy_(0, indices, part)
                            return output
                        result = _original(q[self.order], k, v, self.q_cu, self.kv_cu, self.q_max, self.kv_max)
                        return result[self.restore]
                    return _original(q, k, v, cq, ck, mq, mk)

                def after(block, args, output, _index=index):
                    self.live_kv.pop(_index, None)

                self.replace_attention(block, "varlen_cross_attn", MethodType(dispatch, block))
                self.handle(block.register_forward_pre_hook(before, with_kwargs=True))
                self.handle(block.register_forward_hook(after, always_call=True))
            self.callback(self._release)
            return self
        except BaseException:
            self.close()
            raise

    def _release(self):
        self.active = self.prepared = False
        self.live_kv.clear()
        self.cond_feats = self.coords = self.order = self.restore = self.q_cu = self.kv_cu = None
        self.batches = []

    def _prepare_batches(self):
        if not self.batch:
            return
        qb, kb = self.q_cu.cpu().tolist(), self.kv_cu.cpu().tolist()
        for start in range(0, len(qb) - 1, self.batch):
            stop = min(start + self.batch, len(qb) - 1)
            cq = self.q_cu[start:stop + 1] - qb[start]
            ck = self.kv_cu[start:stop + 1] - kb[start]
            self.batches.append((self.order[qb[start]:qb[stop]], kb[start], kb[stop], cq, ck,
                                 int(max(np.diff(qb[start:stop + 1]))), int(max(np.diff(kb[start:stop + 1])))))

    def _before(self, model, args, kwargs):
        self.active = False
        resolution = int(kwargs["latent_resolution"][0]) * model.block_size
        if resolution <= 512:
            return
        if not self.prepared or resolution != self.target * model.block_size:
            raise RuntimeError("Prepare crop conditions for this stage before model forward")
        cond = kwargs.get("cond", args[2] if len(args) > 2 else None)
        if cond is None or len(cond) != 1:
            raise ValueError("Crop sampling requires exactly one condition")
        if cond[0] is None:
            self.negative_calls += 1
            return
        x = args[0] if args else kwargs["x"]
        context = kwargs.get("context", args[4] if len(args) > 4 else None)
        coords, _, signature = _trunk_attention_inputs(x, context)
        if signature != self.coord_signature:
            if not torch.equal(coords, self.coords):
                raise RuntimeError("Crop query coordinates changed after preparation")
            self.coord_signature = signature
        self.active = True
        self.positive_calls += 1

    @torch.no_grad()
    def prepare(self, coords, cameras, prompt, target_latent_resolution, *, prompt_template=None):
        self._release()
        self.toolkit._verify_prepared(self.images)
        if len(cameras) != len(self.images.originals):
            raise ValueError("Every input view must have a calibrated camera")
        self.target = int(target_latent_resolution)
        if self.target < 64:
            raise ValueError("Crop stages must be at least 1024")
        origins, self.order, self.restore, self.q_cu, self.q_max = _window_query_layout(
            coords.to(self.toolkit.device), self.target, self.window)
        encoded, lengths, windows = [], [], []
        sources = list(self.images.originals)
        for index, alpha in enumerate(self.images.original_alphas):
            if alpha is not None:
                image = sources[index]
                sources[index] = Image.composite(image, Image.new("RGB", image.size), alpha)
        global_inputs = []
        window_prompt = prompt
        if self.condition_mode == "global-local":
            global_inputs = [
                torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255
                for image in sources
            ]
            labels = []
            count = len(global_inputs)
            for offset, branch in ((0, "global"), (count, "local")):
                if not self.paired_geometry:
                    labels.extend(f"Picture {offset + index + 1} shows appearance. "
                                  f"Picture {offset + index + 1}: {branch}." for index in range(count))
                    continue
                for index in range(0, count, 2):
                    appearance, geometry = offset + index + 1, offset + index + 2
                    labels.append(
                        f"Picture {appearance} shows appearance; Picture {geometry} shows geometry. "
                        f"Pictures {appearance} and {geometry}: {branch}.")
            window_prompt = " ".join([prompt, *labels]).strip()
        session = getattr(self.toolkit.conditioner, "encoding_session", nullcontext)
        with _isolated_rng(self.toolkit.device), session():
            for number, origin in enumerate(origins.cpu().tolist()):
                inputs, views = [], []
                for index, image in enumerate(sources):
                    camera = cameras[index]
                    source_k = self.images.condition_to_source[index] @ camera["camera_matrix_pixels"]
                    try:
                        box, reason = _projected_crop_box(origin, window_size=self.window, latent_resolution=self.target,
                                                          extrinsics=camera["extrinsics"], camera_matrix=source_k,
                                                          image_size=image.size, padding=self.padding, outside_policy=self.outside_policy)
                    except ValueError as exc:
                        raise ValueError(f"Crop window {number}, view {index}: {exc}") from exc
                    # Never crop a resized condition tensor or normalize an
                    # original-pixel crop for a second time.
                    crop = image.crop(box)
                    inputs.append(torch.from_numpy(np.asarray(crop).copy()).permute(2, 0, 1).float() / 255)
                    views.append({"image_index": index, "box": list(box), "source_size": image.size,
                                  "visibility": reason or "image_intersection"})
                local_cond = self.toolkit._encode_condition(
                    global_inputs + inputs, window_prompt, self.target, preserve_image_aspect=True,
                    **({"prompt_template": prompt_template} if prompt_template is not None else {}))
                feats, _, _, _ = self.model._prepare_semantic_cond(local_cond)
                encoded.append(feats.cpu())
                lengths.append(len(feats))
                windows.append({
                    "window": number, "origin": origin, "views": views, "condition_tokens": len(feats),
                    "dino_metadata": (deepcopy(getattr(local_cond[0]["dino_context"], "_trellis_cond_meta", None))
                                      if local_cond[0] is not None else None),
                })
                del feats, local_cond
        self.cond_feats = torch.cat(encoded).to(self.toolkit.device)
        counts = torch.tensor(lengths, device=self.toolkit.device, dtype=torch.int32)
        self.kv_cu = torch.cat((counts.new_zeros(1), counts.cumsum(0))).int()
        self.kv_max = max(lengths)
        self._prepare_batches()
        self.coords, self.coord_signature = coords, _signature(coords)
        self.records.append({"resolution": self.target * self.model.block_size, "windows": windows,
                             "crop_source": "original_rgb_pixels", "padding": self.padding,
                             "outside_policy": self.outside_policy, "condition_tokens": len(self.cond_feats),
                             "query_tokens": len(coords),
                             "prompt_template": prompt_template or self.toolkit.prompt_template})
        if self.condition_mode != "local":
            self.records[-1].update(condition_mode=self.condition_mode,
                                    global_image_count=len(global_inputs),
                                    window_prompt=window_prompt)
            if not self.paired_geometry:
                self.records[-1]["paired_geometry"] = False
        self.prepared = True


class _CompiledBlocks(_Changes):
    """Compile original forwards; attention dispatch and hooks remain eager."""

    def __init__(self, model, *, backend="inductor", dynamic=True):
        super().__init__()
        if model.training or getattr(model, "_is_compiled", False):
            raise ValueError("Compilation requires an uncompiled eval model")
        self.model, self.backend, self.dynamic = model, backend, dynamic
        self.forwards = []

    def __enter__(self):
        super().__enter__()
        try:
            modules = []
            for group in ("mm_encoder_blocks", "enc_blocks", "blocks", "dec_blocks"):
                modules.extend((f"{group}.{i}", _unwrap(block)) for i, block in enumerate(getattr(self.model, group)))
            modules.append(("out_layer", _unwrap(self.model.out_layer)))
            for name, module in modules:
                for method in ("varlen_self_attn", "varlen_cross_attn"):
                    if hasattr(module, "attention_impl") or hasattr(module, method):
                        self.replace_attention(module, method, torch.compiler.disable(self.attention_method(module, method)))
                original = module.forward
                compiled = torch.compile(original, backend=self.backend, dynamic=self.dynamic, fullgraph=False)
                self.replace(module, "forward", compiled)
                self.forwards.append((name, module, original, compiled))
            self.callback(self.forwards.clear)
            return self
        except BaseException:
            self.close()
            self.forwards.clear()
            raise

    @contextmanager
    def eager(self):
        # Do not trace diagnostic hook tensors/state into a reusable graph.
        with _Changes() as changes:
            for _, module, original, _ in self.forwards:
                changes.replace(module, "forward", original)
            yield


@contextmanager
def _reuse_guidance_encoder(model, state, enabled):
    """Share only the condition-independent encoder within one CFG pair."""
    if not enabled:
        yield
        return
    original = model._encode_voxel_tokens
    cached = {}

    def encode(owner, tensor, voxel_mod, mod_idx, **options):
        eligible = (tensor is state and options.get("inference_offload_mid")
                    and not options.get("inference_offload_trunk"))
        signature = (_signature(tensor.feats), _signature(tensor.coords))
        if (eligible and cached and cached["signature"] == signature
                and cached["options"] == options
                and torch.equal(cached["voxel_mod"], voxel_mod)
                and torch.equal(cached["mod_idx"], mod_idx)
                and _signature(cached["middle"]) == cached["middle_signature"]):
            return cached["middle"], cached["trunk"].clone()
        middle, trunk = original(tensor, voxel_mod, mod_idx, **options)
        if eligible and middle.device.type == "cpu":
            cached.update(signature=signature, options=dict(options),
                          voxel_mod=voxel_mod.clone(), mod_idx=mod_idx.clone(),
                          middle=middle, middle_signature=_signature(middle), trunk=trunk.clone())
        return middle, trunk

    with _Changes() as changes:
        changes.replace(model, "_encode_voxel_tokens", MethodType(encode, model))
        try:
            yield
        finally:
            cached.clear()


@torch.no_grad()
def _sample_stage(model, noise, condition, *, sigma_min, pred_type, resolution, steps,
                  rescale_t, guidance_strength, guidance_interval, internal_guidance_strength,
                  internal_guidance_interval, guidance_rescale, low_vram, voxel_chunk_size,
                  guidance_chunk_size, negative_condition, verbose, context=None,
                  use_hypersphere=False, hypersphere_normalization=None,
                  inference_voxel_chunk_size=0, inference_trunk_chunk_size=0,
                  inference_offload_voxel_mid=False, reuse_guidance_encoder=False,
                  inference_offload_predictions=False, inference_offload_voxel_io=False):
    from trellis3.pipelines.samplers import FlowEulerSampler, FlowEulerGuidanceIntervalSampler
    kwargs = {"latent_resolution": [resolution // model.block_size]}
    if inference_voxel_chunk_size:
        kwargs["inference_voxel_chunk_size"] = inference_voxel_chunk_size
    if inference_trunk_chunk_size:
        kwargs["inference_trunk_chunk_size"] = inference_trunk_chunk_size
    if inference_offload_voxel_mid:
        kwargs["inference_offload_voxel_mid"] = True
    if inference_offload_voxel_io:
        if (not low_vram or not inference_offload_voxel_mid or noise.device.type != "cpu"
                or resolution < 1024 or reuse_guidance_encoder
                or inference_offload_predictions):
            raise ValueError("CPU voxel I/O requires CPU high-resolution state and canonical Euler offload")
        kwargs["inference_offload_voxel_io"] = True
    if context is not None:
        if low_vram:
            raise ValueError("Geometry context requires low_vram=False; voxel chunking is unsupported")
        kwargs["context"] = context
    if use_hypersphere:
        kwargs.update(use_hypersphere=True, hypersphere_normalization=hypersphere_normalization)
    if low_vram and resolution >= 1024:
        kwargs["inference_voxel_chunk_size"] = voxel_chunk_size
    fast = (low_vram and resolution >= 1024 and pred_type == "x_0" and guidance_rescale == 0
            and not use_hypersphere and not inference_offload_voxel_io)
    if inference_offload_predictions and not fast:
        raise ValueError("Prediction offload requires the high-resolution fast Euler sampler")
    if not fast:
        # Explicit normal-sampler fallback, never silently drop a supported
        # guidance mode. No history/x0 is retained even in this branch.
        guided = low_vram or guidance_strength != 1 or guidance_rescale > 0
        sampler = (FlowEulerGuidanceIntervalSampler if guided else FlowEulerSampler)(
            sigma_min=sigma_min, pred_type=pred_type,
            pointwise_chunk_size=guidance_chunk_size if inference_offload_voxel_io else inference_voxel_chunk_size,
            offload_state_to_cpu=inference_offload_voxel_io)
        if guided:
            kwargs.update(neg_cond=negative_condition, guidance_strength=guidance_strength,
                          guidance_interval=guidance_interval, guidance_rescale=guidance_rescale)
        return sampler.sample(model, noise, cond=condition, steps=steps, rescale_t=rescale_t,
                              internal_guidance_strength=internal_guidance_strength,
                              internal_guidance_interval=internal_guidance_interval,
                              save_history=False, verbose=verbose, **kwargs).samples
    if model.training or noise.feats.dtype != torch.float32:
        raise ValueError("Fast Euler requires eval model and FP32 noise")
    # Same float64 NumPy schedule and evaluation order as FlowEulerSampler.
    times = np.linspace(1, 0, steps + 1)
    times = (rescale_t * times / (1 + (rescale_t - 1) * times)).tolist()
    state = noise
    for t, previous in zip(times[:-1], times[1:]):
        strength = guidance_strength if guidance_interval[0] <= t <= guidance_interval[1] else 1
        internal = internal_guidance_strength != 1 and internal_guidance_interval[0] <= t <= internal_guidance_interval[1]
        time = torch.tensor([1000 * float(t)], device=state.device, dtype=torch.float32)
        with _reuse_guidance_encoder(
                model, state, reuse_guidance_encoder and inference_offload_voxel_mid and strength != 1):
            prediction = model(state, time, condition, return_intermediate=internal, **kwargs)
            positive = FlowEulerSampler._split_internal_prediction(prediction) if internal else (prediction,)
            offloaded = inference_offload_predictions and strength != 1
            if offloaded:
                positive = tuple(SimpleNamespace(feats=part.feats.cpu()) for part in positive)
                prediction = None
            negative = model(state, time, negative_condition, return_intermediate=False, **kwargs) if strength != 1 else None
        for start in range(0, len(state.feats), guidance_chunk_size):
            stop = min(start + guidance_chunk_size, len(state.feats))
            pos = positive[0].feats[start:stop].to(device=state.device, dtype=torch.float32)
            pred = pos
            if negative is not None:
                neg = negative.feats[start:stop].float()
                pred = strength * pos + (1 - strength) * neg
            if internal:
                mid = positive[1].feats[start:stop].to(device=state.device, dtype=torch.float32)
                pred = pred + (internal_guidance_strength - 1) * (pos - mid)
            current = state.feats[start:stop]
            velocity = ((1 - sigma_min) * current - pred) / (sigma_min + (1 - sigma_min) * t)
            current.copy_(current - (t - previous) * velocity)
            # FP32 slices otherwise retain whole predictions into the next step.
            del pos, pred, current, velocity
            if negative is not None:
                del neg
            if internal:
                del mid
        del prediction, positive, negative
    return state


def _orbit_camera(yaw, pitch, *, image_size, radius=2., fov=30.):
    """Z-up world -> OpenCV camera (+X right, +Y down, +Z forward)."""
    width, height = image_size
    eye = radius * np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)])
    forward = -eye / np.linalg.norm(eye)
    # Match utils3d.extrinsics_look_at: world up is camera -Y, not +Y.
    # The old cross order negated BOTH image axes (a 180-degree camera roll).
    right = np.cross([0., 0., -1.], forward)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack((right, down, forward))
    extrinsics = np.eye(4)
    extrinsics[:3, :3], extrinsics[:3, 3] = rotation, -rotation @ eye
    focal = .5 * width / np.tan(np.deg2rad(fov) * .5)
    return {"extrinsics": extrinsics,
            "camera_matrix_pixels": np.array([[focal, 0., (width - 1) / 2], [0., focal, (height - 1) / 2], [0., 0., 1.]]),
            "intrinsics": np.array([[focal / width, 0., .5], [0., focal / height, .5], [0., 0., 1.]]),
            "image_size": (width, height)}


class Trellis3ShapeToolkit:
    def __init__(self, model=None, conditioner=None, *, device="cuda", normalization=None,
                 trunc_voxels=8.0, sigma_min=1e-5, pred_type="x_0", condition_size=1024,
                 prompt_template="3d_asset_generation", offload_feature_extractor=True):
        self.model, self.conditioner = model, conditioner
        self.device = torch.device(device)
        self.condition_size = _positive(condition_size, "condition_size")
        self.trunc_voxels, self.sigma_min = float(trunc_voxels), float(sigma_min)
        if not math.isfinite(self.trunc_voxels) or self.trunc_voxels <= 0:
            raise ValueError("trunc_voxels must be positive and finite")
        if not math.isfinite(self.sigma_min) or not 0 < self.sigma_min < 1:
            raise ValueError("sigma_min must be strictly between 0 and 1")
        if pred_type not in ("x_0", "v", "eps"):
            raise ValueError("pred_type must be x_0, v or eps")
        self.pred_type, self.normalization = pred_type, None
        if normalization is not None:
            mean, std = np.asarray(normalization["mean"]), np.asarray(normalization["std"])
            if mean.shape != (4,) or std.shape != (4,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
                raise ValueError("Normalization needs four finite means and four positive standard deviations")
            self.normalization = {"mean": mean.tolist(), "std": std.tolist()}
        self.prompt_template, self.offload_features = str(prompt_template), bool(offload_feature_extractor)
        self.config, self.checkpoint_metadata = None, {}
        self._lock = threading.Lock()
        if model is not None:
            self._validate_model()


    def _validate_model(self):
        model = self.model
        if model is None:
            raise ValueError("This operation requires a denoiser model")
        if model.training:
            raise ValueError("Denoiser must already be in eval mode")
        if (model.block_size, model.in_channels, model.out_channels) != (16, 4, 4):
            raise ValueError("Only direct block16 four-channel vecfields are supported")
        if hasattr(model, "_cache_scope"):
            raise RuntimeError("Model already has an active kv_cache; nested scopes are prohibited")
        if getattr(model, "_is_compiled", False) or hasattr(model, "_orig_mod"):
            raise ValueError("Supply an uncompiled model; use sample(compile_blocks=True)")
        modules = [model.out_layer]
        for group in ("mm_encoder_blocks", "enc_blocks", "blocks", "dec_blocks"):
            modules.extend(getattr(model, group))
        for wrapped in modules:
            block = _unwrap(wrapped)
            if hasattr(block, "_orig_mod") or hasattr(block.forward, "_torchdynamo_orig_callable"):
                raise ValueError("Precompiled blocks cannot be safely restored")
        parameter = next(model.parameters(), None)
        if parameter is not None:
            expected = self.device
            actual = parameter.device
            if actual.type != expected.type or (expected.index is not None and expected.index != actual.index):
                raise ValueError(f"Model is on {actual}, toolkit device is {expected}")


    @contextmanager
    def _exclusive(self, require_model=True):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Toolkit is not reentrant")
        shared, acquired = None, False
        try:
            if self.model is not None:
                with _REGISTRY_LOCK:
                    shared = _MODEL_LOCKS.setdefault(self.model, threading.Lock())
                acquired = shared.acquire(blocking=False)
                if not acquired:
                    raise RuntimeError("Another toolkit call is using this model")
            if require_model:
                self._validate_model()
            with torch.cuda.device(self.device) if self.device.type == "cuda" and require_model else nullcontext():
                yield
        finally:
            if acquired:
                shared.release()
            self._lock.release()


    def preprocess_images(self, images, *, rembg=None, condition_size=None):
        """Prepare ordered PIL/path inputs with verified original-pixel affines.

        ``rembg=None``: historical alpha-bbox preprocessing only. ``rembg=False``:
        normalize cached RGBA without loading a model. ``rembg=True``: lazy
        RMBG-2.0, or pass a callable returning same-size RGBA. These paths
        compose historical RMBG normalization and the second
        canonical square crop. Does not persist or overwrite any input image.
        """
        if isinstance(images, PreparedShapeImages):
            self._verify_prepared(images)
            return images
        if isinstance(images, (str, Path, Image.Image)):
            images = [images]
        images = list(images)
        size = self.condition_size if condition_size is None else _positive(condition_size, "condition_size")
        if not images:
            raise ValueError("At least one image required")
        owned_rembg = None
        if rembg is True:
            from .rembg import RMBG2
            if not hasattr(self, "_rembg"):
                self._rembg = RMBG2(self.device)
            owned_rembg = self._rembg
            rembg = owned_rembg
        elif rembg is not None and rembg is not False and not callable(rembg):
            raise ValueError("rembg must be None, False, True or a same-size RGBA callable")
        originals, views, tensors, transforms, records, alphas = [], [], [], [], [], []
        try:
            for value in images:
                source = value.copy() if isinstance(value, Image.Image) else _open_image(value)
                if "A" in source.getbands() or "transparency" in source.info:
                    source = source.convert("RGBA")
                original = source.convert("RGB")
                alpha = source.convert("RGBA").getchannel("A") if (
                    "A" in source.getbands() or "transparency" in source.info) else None
                transform = np.eye(3, dtype=np.float64)
                info = {}
                if rembg is not None and not (rembg is False and source.mode != "RGBA"):
                    source, transform, info, alpha = _normalize_rembg(source, rembg, return_alpha=True)
                tensor, second, box = _canonical_image(source, size)
                view = Image.fromarray((tensor.permute(1, 2, 0).clamp(0, 1) * 255).byte().numpy())
                affine = transform @ second
                if not np.isfinite(affine).all() or np.linalg.det(affine) <= 0:
                    raise ValueError("Invalid source-to-condition affine")
                originals.append(original)
                alphas.append(alpha)
                views.append(view)
                tensors.append(tensor)
                transforms.append(affine)
                records.append({"source": str(value) if isinstance(value, (str, Path)) else None,
                                "source_size": original.size, "condition_size": view.size,
                                "condition_crop_box": box, "condition_to_source": affine.tolist(),
                                "original_rgb_sha256": _pixel_hash(original), "condition_rgb_sha256": _pixel_hash(view),
                                "original_alpha_sha256": _pixel_hash(alpha) if alpha is not None else None,
                                "condition_tensor_sha256": _tensor_hash(tensor), "affine_verified": True, **info})
        finally:
            if owned_rembg is not None:
                owned_rembg.offload()
        return PreparedShapeImages(tuple(originals), tuple(views), tuple(tensors), tuple(transforms), tuple(records),
                                   tuple(alphas))


    @staticmethod
    def _verify_prepared(prepared):
        if not isinstance(prepared, PreparedShapeImages) or not prepared.originals:
            raise ValueError("Original-pixel PreparedShapeImages required")
        count = len(prepared.originals)
        if prepared.original_alphas and len(prepared.original_alphas) != count:
            raise ValueError("Every view must have an original alpha entry")
        if any(len(getattr(prepared, field)) != count for field in ("images", "tensors", "condition_to_source", "metadata")):
            raise ValueError("Every view must have pixels, tensor and verified affine")
        for original, view, tensor, affine, record in zip(prepared.originals, prepared.images, prepared.tensors,
                                                          prepared.condition_to_source, prepared.metadata, strict=True):
            if (not record.get("affine_verified") or _pixel_hash(original) != record["original_rgb_sha256"]
                    or _pixel_hash(view) != record["condition_rgb_sha256"] or _tensor_hash(tensor) != record["condition_tensor_sha256"]
                    or not np.array_equal(affine, np.asarray(record["condition_to_source"]))):
                raise ValueError("Prepared source pixels, conditions or affine were modified")
        for original, alpha, record in zip(prepared.originals,
                                           prepared.original_alphas or (None,) * count, prepared.metadata, strict=True):
            if alpha is not None and (alpha.mode != "L" or alpha.size != original.size):
                raise ValueError("Prepared original alpha shape or mode was modified")
            if (None if alpha is None else _pixel_hash(alpha)) != record.get("original_alpha_sha256"):
                raise ValueError("Prepared original alpha was modified")


    def _ensure_conditioner(self):
        if self.conditioner is None:
            if self.config is None:
                raise ValueError("Supply a conditioner or an explicit cond; image encoding needs checkpoint feature config")
            with _isolated_rng(self.device):
                self.conditioner = _SequenceConditioner(self.config, self.device, self.prompt_template, self.offload_features)


    def get_conditioner(self):
        """Return the lazy shared MM encoder without changing its task template."""
        with self._lock:
            self._ensure_conditioner()
            return self.conditioner


    def _encode_condition(self, tensors, prompt, latent_resolution, **spatial):
        self._ensure_conditioner()
        conditioner = self.conditioner
        if hasattr(conditioner, "encode"):
            condition = conditioner.encode(tensors, prompt, latent_resolution=latent_resolution, **spatial)
        else:
            if spatial:
                raise ValueError("Per-call task/spatial conditioning requires a conditioner with encode()")
            if not all(hasattr(conditioner, name) for name in ("set_inputs", "set_latent_resolution")):
                raise ValueError("Conditioner must encode all views via encode() or set_inputs() sequence protocol")
            # Restore mutable legacy adapter state even when encoding fails.
            old = {name: getattr(conditioner, name) for name in ("sequence", "last_condition", "latent_resolution", "prompt") if hasattr(conditioner, name)}
            extractor = getattr(conditioner, "extractor", None)
            try:
                if extractor is not None and self.offload_features:
                    extractor.to(self.device)
                conditioner.set_latent_resolution(latent_resolution)
                conditioner.set_inputs(tensors, prompt)
                # The image-batch argument is a placeholder; sequence contains
                # ALL views, as in the canonical DatasetSequenceConditioner.
                placeholder = tensors[0][None] if tensors else torch.zeros(1, 3, 1, 1)
                condition = conditioner(placeholder)
            finally:
                for name, value in old.items():
                    setattr(conditioner, name, value)
                if extractor is not None and self.offload_features:
                    extractor.to("cpu")
        if not isinstance(condition, (list, tuple)) or len(condition) != 1:
            raise ValueError("Conditioner must return a one-sample condition list")
        return condition


    @staticmethod
    def _clear_condition_cache(model):
        # One outer kv_cache for the whole cascade. For dynamic DINO, release
        # stale condition references BEFORE the next feature-model upload.
        scope = model._cache_scope
        for key in ("semantic", "spatial_dino", "spatial", "spatial_window"):
            scope[key].clear()


    @staticmethod
    def _stages(resolution, stages, steps):
        resolution, steps = _positive(resolution, "resolution"), _positive(steps, "steps")
        if resolution < 128 or resolution % 16:
            raise ValueError("Final resolution must be >=128 and divisible by 16")
        if stages is None:
            if resolution not in (128, 256, 512, 1024, 2048):
                raise ValueError("Custom output resolution requires explicit refinement stages")
            stages = [(r, 2 if r == 256 else 1, None) for r in (256, 512, 1024, 2048) if r <= resolution]
        plan = [(128, 0, steps)]
        for entry in stages:
            parts = str(entry).split(":") if isinstance(entry, str) else list(entry)
            if len(parts) not in (2, 3):
                raise ValueError("Stages are refinement (resolution, band[, steps]) tuples or R:B[:S] strings")
            r = int(parts[0])
            band = 0 if str(parts[1]).lower() == "none" else int(parts[1])
            count = steps if len(parts) == 2 or parts[2] is None else int(parts[2])
            previous = plan[-1][0]
            if r <= previous or r % previous or band < 0 or count <= 0:
                raise ValueError("Increasing divisible stages, nonnegative bands and positive steps required")
            factor = r // previous
            if factor & (factor - 1):
                raise ValueError("Stage ratios must be powers of two")
            plan.append((r, band, count))
        if plan[-1][0] != resolution:
            raise ValueError("Last stage must equal requested output resolution")
        return plan


    def sample_local(self, images=None, **kwargs):
        """sample(..., local_attention=True); all other defaults unchanged."""
        if kwargs.get("local_attention") is False:
            raise ValueError("sample_local cannot disable local attention")
        return self.sample(images, **dict(kwargs, local_attention=True))


    def sample_crop(self, images=None, **kwargs):
        """sample(..., local_attention=True, crop_sampling=True)."""
        if kwargs.get("local_attention") is False or kwargs.get("crop_sampling") is False:
            raise ValueError("sample_crop cannot disable local/crop attention")
        return self.sample(images, **dict(kwargs, local_attention=True, crop_sampling=True))


    def _capture_attention(self, samples, condition, latent_resolution, layer, query_chunk_size):
        layout = _build_image_patch_layout(condition, dino_pack_size=self.model.dino_pack_size)
        semantic = self.model._get_semantic_cached(condition)
        keys = semantic["cross_kv"][layer - 1][0]
        if len(keys) != layout["semantic_token_count"]:
            raise ValueError("Semantic KV tokens do not match the image-patch layout")
        with _AttentionCapture(self.model.blocks[layer - 1], keys, layout["key_indices"], query_chunk_size) as capture:
            prediction = self.model(samples, torch.zeros(1, device=self.device), condition,
                                    latent_resolution=[latent_resolution],
                                    inference_voxel_chunk_size=1024 if latent_resolution >= 64 else 0)
            del prediction
        return {**capture.result(len(samples.coords)), "coords": samples.coords.detach().cpu(),
                "latent_resolution": int(latent_resolution), "image_patch_layout": layout, "layer": layer,
                "state": "completed_denoised_endpoint"}


    @torch.no_grad()
    def capture_attention(self, samples, condition, latent_resolution, layer=13, *, local_attention=False,
                          window_size=32, window_batch_size=4, query_chunk_size=32):
        """One endpoint t=0 forward; CPU O(tokens) statistics, never full attention.

        ``layer`` is one-based. Match local_attention to the original sampling
        policy. For crop samples use the returned completed512 diagnostics:
        this standalone method captures global semantic images, not crop KV.
        """
        with self._exclusive(), _isolated_rng(self.device):
            _positive(latent_resolution, "latent_resolution")
            if not 1 <= layer <= len(self.model.blocks):
                raise ValueError("Selected one-based layer does not exist")
            from trellis3.modules.sparse import SparseTensor
            samples = SparseTensor(feats=samples.feats.to(self.device), coords=samples.coords.to(self.device))
            if (samples.coords[:, 0] != 0).any():
                raise ValueError("Attention capture requires one sample")
            local = _LocalAttention(self.model, window_size=window_size, window_batch_size=window_batch_size) if local_attention else nullcontext()
            with local, self.model.kv_cache():
                return self._capture_attention(samples, condition, latent_resolution, layer, query_chunk_size)


    @staticmethod
    def solve_camera(object_points, image_points, *, image_size, patch_size=(1., 1.), seed=0):
        """Return +Z-forward world-to-camera, pixel/normalized K and PnP metrics.

        OpenCV's thread-local RNG is seeded for RANSAC. No autograd, renderer or
        differentiable optimizer is involved; focal fitting is finite-difference.
        """
        import cv2
        cv2.setRNGSeed(int(seed) % (2**31 - 1))
        camera = _estimate_camera(object_points, image_points, image_size=image_size, patch_size=patch_size)
        camera["image_size"] = tuple(map(int, image_size))
        return camera


    @staticmethod
    def solve_attention_cameras(diagnostics, images, *, max_points=256, seed=0):
        """Calibrate all ordered views or raise."""
        views = images.images if isinstance(images, PreparedShapeImages) else tuple(images)
        if len(views) != diagnostics["image_patch_layout"]["num_images"]:
            raise ValueError("Every diagnostic view requires its matching condition image")
        cameras = []
        for index, image in enumerate(views):
            points = _select_pnp_points(diagnostics, image_index=index, image_size=image.size, max_points=max_points)
            h, w = points["grid_size"]
            camera = Trellis3ShapeToolkit.solve_camera(points["object_points"], points["image_points"], image_size=image.size,
                                                       patch_size=(image.width / w, image.height / h), seed=seed)
            cameras.append(camera)
        return cameras
