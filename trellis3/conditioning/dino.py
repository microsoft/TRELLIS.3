"""DINOv3 CPU preprocessing, patch scheduling and frozen image extraction."""
import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch import nn

from ..utils.image_utils import cover_crop_mapping, fit_image
from .common import DTYPES, _apply_rotary_pos_emb, _compile_feature_function, _select_late_evenly_spaced_layers
from .types import DinoPreprocessedItem


def _patchify_dino(image: torch.Tensor, patch_size: int) -> torch.Tensor:
    channels, height, width = image.shape
    if channels != 3 or any(size <= 0 or size % patch_size for size in (height, width)):
        raise ValueError("DINO image dimensions must be positive multiples of the patch size, with 3 channels")
    return image.reshape(channels, height // patch_size, patch_size, width // patch_size, patch_size).permute(
        1, 3, 0, 2, 4,
    ).reshape(-1, channels * patch_size * patch_size).contiguous()


def _dino_image_requests(
    item: DinoPreprocessedItem, patch_size: int,
) -> List[Tuple[torch.Tensor, Tuple[int, int], Dict[str, Any]]]:
    """Validate transport once, then expose per-image patch views in prompt order."""
    if any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0 for n in item.image_counts):
        raise ValueError("DINO image_counts must be nonnegative integers")
    count = sum(item.image_counts)
    if item.metadata and len(item.metadata) != count:
        raise ValueError("DINO metadata must align with all images")
    metadata = item.metadata or [{} for _ in range(count)]
    if item.patch_size != patch_size or len(item.grids) != count:
        raise ValueError("DINO packed patch size and grids must align with images")
    grids = item.grids
    if any(len(grid) != 2 or any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n <= 0
                                 for n in grid) for grid in grids):
        raise ValueError("DINO grids must be positive integer H/W pairs")
    lengths = [h * w for h, w in grids]
    pixels = item.patch_pixels
    if (pixels.ndim != 2 or pixels.shape != (sum(lengths), 3 * patch_size * patch_size)
            or not pixels.is_floating_point() or not pixels.is_contiguous()):
        raise ValueError("DINO packed pixels must be contiguous floating [sum(patches),3*patch_size**2]")
    return list(zip(pixels.split(lengths), [tuple(grid) for grid in grids], metadata))


def _schedule_dino_requests(lengths: Sequence[int], cap: int) -> List[List[int]]:
    if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
        raise ValueError("dino_max_batch_tokens must be a positive integer")
    batches, totals = [], []
    for index in sorted(range(len(lengths)), key=lambda i: (-lengths[i], i)):
        length = lengths[index]
        if length <= 0:
            raise ValueError("DINO sequence lengths must be positive")
        for batch, total_index in zip(batches, range(len(totals))):
            if totals[total_index] + length <= cap:
                batch.append(index)
                totals[total_index] += length
                break
        else:
            batches.append([index])
            totals.append(length)
    return batches


class DinoV3FeaturePreprocessor:
    def __init__(
        self,
        model_name: str = "facebook/dinov3-vitl16-pretrain-lvd1689m",
        dino_image_size: int = 512,
        patch_tokens_only: bool = True,
    ):
        from torchvision import transforms
        from transformers import AutoConfig

        self.model_name = model_name
        self.dino_image_size = int(dino_image_size)
        self.patch_tokens_only = bool(patch_tokens_only)
        self.config = AutoConfig.from_pretrained(model_name)
        self.transform = transforms.Compose([
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def preprocess_images(
        self,
        images: Sequence[Image.Image],
        dino_image_size: Optional[Union[int, Tuple[int, int]]] = None,
        image_crop_boxes: Optional[Sequence[Optional[Sequence[float]]]] = None,
        resize_only: bool = False,
    ) -> torch.Tensor:
        """Resize a bucket, expanding required crops to cover each explicit H/W ratio."""
        size = self.dino_image_size if dino_image_size is None else dino_image_size
        patch_size = int(self.config.patch_size)
        dimensions = (size, size) if np.isscalar(size) else tuple(size)
        if len(dimensions) != 2 or any(
            isinstance(value, (bool, np.bool_)) or int(value) != value
            or int(value) <= 0 or int(value) % patch_size
            for value in dimensions
        ):
            raise ValueError("dino_image_size must be a positive integer multiple of the DINO patch size")
        height, width = map(int, dimensions)
        crops = [None] * len(images) if image_crop_boxes is None else image_crop_boxes
        if len(crops) != len(images):
            raise ValueError("DINO crop boxes must align with images")
        tensors = []
        for image, crop in zip(images, crops):
            if resize_only and crop is not None:
                raise ValueError("Resize-only DINO inputs must already be cropped")
            if (np.isscalar(size) or resize_only) and crop is None:
                resized = image.convert("RGB").resize((width, height), Image.LANCZOS)
            else:
                resized = fit_image(image, (height, width), crop)
            array = np.array(resized).astype(np.float32) / 255.0
            tensors.append(torch.from_numpy(array).permute(2, 0, 1).float())
        image_batch = torch.stack(tensors, dim=0)
        return self.transform(image_batch)


    def metadata_for_image_batch(self, image_batch: torch.Tensor) -> List[Dict[str, Any]]:
        patch_size = int(self.config.patch_size)
        grid_height = int(image_batch.shape[-2]) // patch_size
        grid_width = int(image_batch.shape[-1]) // patch_size
        prefix_tokens = 1 + int(getattr(self.config, "num_register_tokens", 0))
        original_prefix_tokens = prefix_tokens
        if self.patch_tokens_only:
            prefix_tokens = 0
        return [
            {
                "grid_size": [grid_height, grid_width],
                "prefix_tokens": int(prefix_tokens),
                "original_prefix_tokens": int(original_prefix_tokens),
                "patch_tokens_only": self.patch_tokens_only,
            }
            for _ in range(image_batch.shape[0])
        ]

    def preprocess(self, dino_input: Dict[str, Any]) -> DinoPreprocessedItem:
        images_by_sample = dino_input["images_by_sample"]
        counts = [len(images) for images in images_by_sample]
        flat_images = [image for images in images_by_sample for image in images]
        if len(flat_images) == 0:
            patch_size = int(self.config.patch_size)
            return DinoPreprocessedItem(
                image_counts=counts, metadata=[], patch_pixels=torch.empty((0, 3 * patch_size ** 2)),
                grids=[], patch_size=patch_size,
            )
        crops = dino_input.get("image_crop_boxes", [None] * len(flat_images))
        if len(crops) != len(flat_images):
            raise ValueError("DINO crop boxes must align with prompt images")
        sizes = dino_input.get("dino_image_sizes")
        if sizes is not None:
            if len(sizes) != len(flat_images):
                raise ValueError("DINO per-image sizes must align with prompt images")
            if any(np.isscalar(size) or len(size) != 2 for size in sizes):
                raise ValueError("DINO per-image sizes must contain H/W pairs")
        else:
            size = dino_input.get("dino_image_size")
            sizes = [self.dino_image_size if size is None else size] * len(flat_images)
        patches, grids, metadata = [], [], []
        resize_only = dino_input.get("resize_only", False)
        for index, (image, size, required_crop) in enumerate(zip(flat_images, sizes, crops)):
            batch = self.preprocess_images([image], size, [required_crop], resize_only=resize_only)
            entry = self.metadata_for_image_batch(batch)[0]
            dimensions = tuple(batch.shape[-2:])
            if not resize_only and (not np.isscalar(size) or required_crop is not None):
                scale, offset, crop = cover_crop_mapping(
                    (image.height, image.width), dimensions, required_crop,
                )
                entry.update(
                    output_size=list(dimensions), resize_scale=scale,
                    padding=[0, 0], resize_offset=list(offset),
                    source_crop_bbox=list(crop),
                    source_padding=[max(0, -crop[0]), max(0, -crop[1]),
                                    max(0, crop[2] - image.width), max(0, crop[3] - image.height)],
                )
                mapping = ("cover", scale, *offset, *crop)
            else:
                mapping = ("resize", image.height, image.width)
                if resize_only:
                    entry.update(output_size=list(dimensions), source_crop_bbox=[0, 0, image.width, image.height],
                                 source_padding=[0, 0, 0, 0], padding=[0, 0],
                                 resize_scale_xy=[dimensions[1] / image.width, dimensions[0] / image.height])
            # Only the joint preprocessor grants provenance for cross-lane reuse.
            if "source_token" in dino_input:
                entry["_dino_reuse_key"] = (dino_input["source_token"], index, dimensions, mapping)
            patches.append(_patchify_dino(batch[0], int(self.config.patch_size)))
            grids.append(tuple(entry["grid_size"]))
            metadata.append(entry)
        return DinoPreprocessedItem(
            image_counts=counts, metadata=metadata,
            patch_pixels=torch.cat(patches).contiguous(), grids=grids, patch_size=int(self.config.patch_size),
        )

class _DinoV3Extractor(nn.Module):
    _DTYPES = DTYPES

    def __init__(
        self,
        model_name: str,
        dtype: str = "bf16",
        num_layers: int = 1,
        layer_indices: Optional[Sequence[int]] = None,
        patch_tokens_only: bool = True,
        attn_implementation: Optional[str] = None,
        compile: bool = False,
        compile_mode: str = "default",
        freeze: bool = True,
        max_batch_tokens: int = 65536,
    ):
        from transformers import DINOv3ViTModel
        from ..modules.attention import normalize_backend

        super().__init__()
        if dtype not in self._DTYPES:
            raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {sorted(self._DTYPES)}")
        self.model_name = model_name
        self.patch_tokens_only = bool(patch_tokens_only)
        _schedule_dino_requests([], max_batch_tokens)
        self.max_batch_tokens = max_batch_tokens
        self.attn_implementation = normalize_backend(attn_implementation)
        self.last_diagnostics: Dict[str, Any] = {}
        torch_dtype = self._DTYPES[dtype]
        # HF's dense layer cannot propagate packed boundaries. Its SDPA path is
        # retained only as an independent-image reference, sharing all weights.
        self.model = DINOv3ViTModel.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            attn_implementation="sdpa",
        )
        self.model.eval()
        if freeze:
            self.model.requires_grad_(False)
        layers = self._layers
        self.layer_indices = _select_late_evenly_spaced_layers(
            len(layers), num_layers, layer_indices=layer_indices,
        )
        self._compiled_packed_tensor = None
        self._compiled_packed_preparation = None
        if compile:
            self._compiled_packed_preparation = _compile_feature_function(
                self._prepare_packed_tensor_impl, compile_mode, dynamic=True,
            )
            self._compiled_packed_tensor = _compile_feature_function(
                self._extract_packed_tensor_impl, compile_mode, dynamic=True,
            )

    @property
    def _layers(self):
        return self.model.layer if hasattr(self.model, "layer") else self.model.model.layer

    @property
    def device(self):
        return next(self.model.parameters()).device

    def _extract_feature_tensor_impl(self, image_batch: torch.Tensor) -> torch.Tensor:
        image_batch = image_batch.to(self.model.embeddings.patch_embeddings.weight.dtype)
        hidden_states = self.model.embeddings(image_batch, bool_masked_pos=None)
        position_embeddings = self.model.rope_embeddings(image_batch)
        selected_features = {}
        selected_indices = set(self.layer_indices)
        last_layer_index = max(self.layer_indices)
        for layer_index, layer_module in enumerate(self._layers):
            hidden_states = layer_module(
                hidden_states,
                position_embeddings=position_embeddings,
            )
            if layer_index in selected_indices:
                selected_features[layer_index] = F.layer_norm(hidden_states, hidden_states.shape[-1:])
            if layer_index == last_layer_index:
                break
        if len(selected_features) == 0:
            raise RuntimeError("No DINO layers were selected")
        return torch.cat([selected_features[index] for index in self.layer_indices], dim=-1)

    def _prepare_packed_tensor_impl(
        self, grids: torch.Tensor, total_tokens: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare all image boundaries, prefix indices and patch RoPE in one tensor graph."""
        prefix = 1 + int(self.model.config.num_register_tokens)
        lengths = grids[:, 0] * grids[:, 1] + prefix
        cu_seqlens = torch.cat((lengths.new_zeros(1), lengths)).cumsum(0, dtype=torch.int32)
        slots = torch.arange(total_tokens, device=grids.device)
        image_ids = torch.searchsorted(cu_seqlens, slots, right=True) - 1
        local = slots - cu_seqlens[image_ids]
        is_prefix = local < prefix
        patch_count = total_tokens - prefix * grids.shape[0]
        token_indices = torch.where(is_prefix, patch_count + local, slots - prefix * (image_ids + 1))
        patch = (local - prefix).clamp_min(0)
        height, width = grids[image_ids].unbind(-1)
        # Match HF's fp32 coordinate/angle construction, even under autocast.
        with torch.autocast(device_type=grids.device.type, enabled=False):
            y = (torch.div(patch, width, rounding_mode="floor").float() + 0.5) / height.float()
            x = (patch.remainder(width).float() + 0.5) / width.float()
            coords = torch.stack((y, x), dim=-1) * 2 - 1
            angles = 2 * math.pi * coords[:, :, None] * self.model.rope_embeddings.inv_freq[None, None, :]
            angles = angles.flatten(1).repeat(1, 2)
            cos = torch.where(is_prefix[:, None], 1.0, angles.cos())
            sin = torch.where(is_prefix[:, None], 0.0, angles.sin())
        dtype = self.model.embeddings.patch_embeddings.weight.dtype
        return token_indices, cos.to(dtype), sin.to(dtype), cu_seqlens

    def _extract_packed_tensor_impl(
        self, pixels: torch.Tensor, token_indices: torch.Tensor,
        cos: torch.Tensor, sin: torch.Tensor, cu_seqlens: torch.Tensor,
        max_seqlen: int, backend: str, reference_lengths: Optional[Tuple[int, ...]],
    ) -> torch.Tensor:
        from ..modules.attention import varlen_attention

        embeddings = self.model.embeddings
        projection = embeddings.patch_embeddings
        patches = F.linear(pixels.to(projection.weight.dtype), projection.weight.flatten(1), projection.bias)
        prefix = torch.cat((embeddings.cls_token[0], embeddings.register_tokens[0]), dim=0)
        hidden_states = torch.cat((patches, prefix), dim=0)[token_indices]
        selected_features = {}
        last_layer_index = max(self.layer_indices)
        for layer_index, layer in enumerate(self._layers):
            normalized = layer.norm1(hidden_states)
            attention = layer.attention
            shape = (-1, attention.num_heads, attention.head_dim)
            query = attention.q_proj(normalized).view(shape)
            key = attention.k_proj(normalized).view(shape)
            value = attention.v_proj(normalized).view(shape)
            query, key = _apply_rotary_pos_emb(query, key, cos, sin)
            attended = varlen_attention(
                query, key, value, cu_seqlens, max_seqlen, backend=backend,
                causal=False, softmax_scale=float(attention.scaling), lengths=reference_lengths,
            )
            hidden_states = hidden_states + layer.layer_scale1(
                attention.o_proj(attended.reshape(hidden_states.shape)),
            )
            hidden_states = hidden_states + layer.layer_scale2(layer.mlp(layer.norm2(hidden_states)))
            if layer_index in self.layer_indices:
                selected_features[layer_index] = F.layer_norm(hidden_states, hidden_states.shape[-1:])
            if layer_index == last_layer_index:
                break
        return torch.cat([selected_features[index] for index in self.layer_indices], dim=-1)

    @torch.no_grad()
    def compute_requests(
        self, requests: Sequence[Tuple[torch.Tensor, Tuple[int, int], Dict[str, Any]]],
        *, dedup_count: int = 0,
    ) -> Tuple[List[torch.Tensor], List[Dict[str, Any]]]:
        from ..modules.attention import resolve_backend

        patch_size = int(self.model.config.patch_size)
        validated_metadata = []
        for pixels, grid, meta in requests:
            if (len(grid) != 2 or any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n <= 0
                                      for n in grid)):
                raise ValueError("DINO grids must be positive integer H/W pairs")
            if (pixels.ndim != 2 or pixels.shape != (grid[0] * grid[1], 3 * patch_size * patch_size)
                    or not pixels.is_floating_point() or not pixels.is_contiguous()):
                raise ValueError("DINO request pixels must be contiguous floating patches matching the grid")
            validated_metadata.append(self._validate_feature_metadata(grid, meta))
        prefix = 1 + int(getattr(self.model.config, "num_register_tokens", 0))
        lengths = [h * w + prefix for _pixels, (h, w), _meta in requests]
        cap = self.max_batch_tokens
        schedule = _schedule_dino_requests(lengths, cap)
        weight = self.model.embeddings.patch_embeddings.weight
        backend = resolve_backend(self.attn_implementation, self.device, dtype=weight.dtype)
        self.last_diagnostics = {
            "cap": cap, "unique_images": len(requests), "unique_tokens": sum(lengths),
            "dedup_count": dedup_count, "microbatch_tokens": [sum(lengths[i] for i in batch) for batch in schedule],
            "microbatch_count": len(schedule),
            "max_seqlen": max(lengths, default=0),
            "oversized_requests": [i for i, length in enumerate(lengths) if length > cap],
            "backend": backend,
        }
        if not requests:
            return [], []
        if self.model.training:
            raise RuntimeError("Packed DINO supports frozen eval inference only")
        features, metadata = {}, {}
        extract = self._compiled_packed_tensor or self._extract_packed_tensor_impl
        prepare = getattr(self, "_compiled_packed_preparation", None) or self._prepare_packed_tensor_impl
        for batch_index, indices in enumerate(schedule):
            batch_lengths = tuple(lengths[i] for i in indices)
            if batch_lengths[0] > cap:
                warnings.warn(
                    f"DINO oversized image request={indices[0]} grid={requests[indices[0]][1]} "
                    f"tokens={batch_lengths[0]} exceeds dino_max_batch_tokens={cap}; running alone without resizing. "
                    "This may OOM.", RuntimeWarning, stacklevel=2,
                )
            try:
                pixels = torch.cat([requests[i][0] for i in indices]).to(device=self.device, dtype=weight.dtype)
                grids = torch.tensor(
                    [requests[i][1] for i in indices], dtype=torch.int64, device=self.device,
                )
                torch._dynamo.mark_dynamic(grids, 0)
                token_indices, cos, sin, cu_seqlens = prepare(grids, sum(batch_lengths))
                output = extract(
                    pixels, token_indices, cos, sin,
                    cu_seqlens, max(batch_lengths), backend,
                    batch_lengths if backend == "sdpa" else None,
                )
                if output.ndim != 2 or output.shape[0] != sum(batch_lengths):
                    raise ValueError(
                        f"DINOv3 produced packed shape {tuple(output.shape)}, expected "
                        f"{sum(batch_lengths)} tokens in a 2D feature tensor"
                    )
                for i, feature in zip(indices, output.split(batch_lengths)):
                    features[i] = feature[prefix:] if self.patch_tokens_only else feature
                    metadata[i] = validated_metadata[i]
                del pixels, output, token_indices, cu_seqlens, cos, sin, grids
            except torch.OutOfMemoryError as error:
                raise torch.OutOfMemoryError(
                    f"DINO packed inference OOM: cap={cap}, microbatch={batch_index}, "
                    f"tokens={sum(batch_lengths)}, grids={[requests[i][1] for i in indices]}, "
                    f"backend={backend}, dtype={weight.dtype}, device={self.device}"
                ) from error
        return [features[i] for i in range(len(requests))], [metadata[i] for i in range(len(requests))]

    def _validate_feature_metadata(self, grid: Tuple[int, int], metadata: Dict[str, Any]) -> Dict[str, Any]:
        prefix = 1 + int(getattr(self.model.config, "num_register_tokens", 0))
        expected = {
            "grid_size": tuple(grid), "prefix_tokens": 0 if self.patch_tokens_only else prefix,
            "original_prefix_tokens": prefix, "patch_tokens_only": self.patch_tokens_only,
        }
        for key, value in expected.items():
            if key in metadata:
                actual = metadata[key]
                if key == "grid_size":
                    if (not isinstance(actual, (list, tuple, np.ndarray))
                            or (isinstance(actual, np.ndarray) and actual.ndim != 1) or len(actual) != 2
                            or any(isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer))
                                   or n <= 0 for n in actual)):
                        raise ValueError("DINO metadata grid_size must be a positive integer H/W pair")
                    actual = tuple(actual)
                elif key == "patch_tokens_only":
                    if not isinstance(actual, (bool, np.bool_)):
                        raise ValueError("DINO metadata patch_tokens_only must be boolean")
                elif isinstance(actual, (bool, np.bool_)) or not isinstance(actual, (int, np.integer)) or actual < 0:
                    raise ValueError(f"DINO metadata {key} must be a nonnegative integer")
                if actual != value:
                    raise ValueError(f"DINO metadata {key} does not match extractor token/grid layout")
        return {**expected, **metadata}

    def _postprocess_features(
        self,
        concat_features: torch.Tensor,
        image_batch: torch.Tensor,
        metadata: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
        config = self.model.config
        patch_size = int(config.patch_size)
        grid_height = int(image_batch.shape[-2]) // patch_size
        grid_width = int(image_batch.shape[-1]) // patch_size
        patch_tokens = grid_height * grid_width
        prefix_tokens = 1 + int(getattr(config, "num_register_tokens", 0))
        expected_tokens = prefix_tokens + patch_tokens
        if int(concat_features.shape[1]) != expected_tokens:
            raise ValueError(
                f"DINOv3 produced {concat_features.shape[1]} tokens, expected "
                f"{expected_tokens} (= 1 cls + {prefix_tokens - 1} registers + {patch_tokens} patches)."
            )
        if self.patch_tokens_only:
            concat_features = concat_features[:, prefix_tokens:]
        if metadata is None:
            metadata = [{} for _ in range(concat_features.shape[0])]
        if len(metadata) != concat_features.shape[0] or concat_features.shape[0] != image_batch.shape[0]:
            raise ValueError("DINO metadata and feature batch sizes must match images")
        validated_metadata = [self._validate_feature_metadata((grid_height, grid_width), meta) for meta in metadata]
        return concat_features, validated_metadata

