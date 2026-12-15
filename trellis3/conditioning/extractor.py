"""Multimodal CPU preprocessing and frozen Qwen/DINO extraction orchestration."""
import uuid
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch import nn

from ..prompts.multimodal import IMAGE_PLACEHOLDER_TEMPLATE, ResolvedPromptTemplate, resolve_prompt_template
from ..utils.image_utils import fit_image
from .common import DTYPES
from .dino import DinoV3FeaturePreprocessor, _DinoV3Extractor, _dino_image_requests, _schedule_dino_requests
from .qwen import Qwen3VLFeaturePreprocessor, _Qwen3VLExtractor
from .spatial import _validate_image_positions, pack_spatial_dino_condition, select_dino_image_size
from .types import (
    MultimodalFeatureExtractorOutput, MultimodalItem, MultimodalPreprocessed,
    MultimodalPreprocessedItem, QwenPreprocessedBatch,
)


class MultimodalFeaturePreprocessor:
    def __init__(
        self,
        mllm_model_name: str = "Qwen/Qwen3-VL-2B-Instruct",
        dino_model_name: str = "facebook/dinov3-vitl16-pretrain-lvd1689m",
        mllm_image_size: int = 384,
        dino_image_size: int = 512,
        dino_patch_tokens_only: bool = True,
        drop_mllm_prefix: bool = True,
        dino_dynamic_resolution: bool = False,
        spatial_dino_image_size: Optional[int] = None,
        spatial_dino_dynamic_resolution: bool = False,
    ):
        self.drop_mllm_prefix = bool(drop_mllm_prefix)
        self.dino_dynamic_resolution = bool(dino_dynamic_resolution)
        self.spatial_dino_image_size = spatial_dino_image_size
        self.spatial_dino_dynamic_resolution = bool(spatial_dino_dynamic_resolution)
        self._computed_prefix_drop_tokens: Dict[str, int] = {}
        self.qwen = Qwen3VLFeaturePreprocessor(model_name=mllm_model_name, image_size=mllm_image_size)
        self.dino = DinoV3FeaturePreprocessor(
            model_name=dino_model_name,
            dino_image_size=dino_image_size,
            patch_tokens_only=dino_patch_tokens_only,
        )

    @staticmethod
    def _image_to_pil(image: Union[Image.Image, torch.Tensor]) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        if isinstance(image, torch.Tensor):
            tensor = image.detach().cpu()
            if tensor.ndim != 3:
                raise ValueError(f"Image tensor items must be 3D, got shape {tuple(tensor.shape)}")
            if tensor.shape[0] in (1, 3):
                tensor = tensor.permute(1, 2, 0)
            array = tensor.float().numpy()
            if array.max() <= 1.0 and array.min() >= 0.0:
                array = array * 255.0
            array = array.clip(0, 255).astype(np.uint8)
            if array.shape[-1] == 1:
                array = np.repeat(array, 3, axis=-1)
            return Image.fromarray(array, "RGB")
        raise ValueError(f"Unsupported image item type: {type(image)}")

    def template_prefix_drop_tokens(self, prompt_template: str) -> int:
        prefix = prompt_template.split("{}", 1)[0]
        prefix_ids = self.qwen.processor.tokenizer(prefix, return_tensors="pt")["input_ids"]
        return int(prefix_ids.shape[1])

    def prefix_drop_len(
        self,
        resolved_prompt: ResolvedPromptTemplate,
        *,
        drop_mllm_prefix: bool,
    ) -> int:
        if not drop_mllm_prefix:
            return 0
        cache_key = resolved_prompt.cache_key
        if cache_key not in self._computed_prefix_drop_tokens:
            self._computed_prefix_drop_tokens[cache_key] = self.template_prefix_drop_tokens(resolved_prompt.template)
        return self._computed_prefix_drop_tokens[cache_key]

    def normalize_item(self, item: MultimodalItem) -> Tuple[Dict[str, Any], Optional[Image.Image]]:
        if isinstance(item, str):
            return {"type": "text", "text": item}, None
        if isinstance(item, (Image.Image, torch.Tensor)):
            image = self._image_to_pil(item)
            return {"type": "image", "image": image}, image
        if isinstance(item, Mapping):
            item_type = item.get("type", item.get("kind", None))
            if item_type == "text":
                text = item.get("text", item.get("content", ""))
                return {"type": "text", "text": str(text)}, None
            if item_type == "image":
                raw_image = item.get("image", item.get("content", None))
                if raw_image is None:
                    raise ValueError("Image mapping item must contain an 'image' or 'content' value")
                image = self._image_to_pil(raw_image)
                return {"type": "image", "image": image}, image
        raise ValueError(f"Unsupported multimodal item: {type(item)}")

    def render_sequence(self, sequence: List[MultimodalItem], prompt_template: str) -> Tuple[str, List[Image.Image]]:
        text_parts = []
        image_parts = []
        images = []
        for item in sequence:
            normalized_item, image = self.normalize_item(item)
            if image is None:
                text = str(normalized_item["text"])
                if text:
                    text_parts.append(text)
            else:
                images.append(image)
                image_parts.append(IMAGE_PLACEHOLDER_TEMPLATE.format(len(images)))
        body = "".join(image_parts) + "\n".join(text_parts)
        return prompt_template.format(body), images

    def build_inputs(
        self,
        batch_sequences: List[List[MultimodalItem]],
        prompt_templates: Sequence[str],
        prefix_drop_lens: Sequence[int],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if len(batch_sequences) != len(prompt_templates):
            raise ValueError("batch_sequences and prompt_templates must have the same length")
        if len(batch_sequences) != len(prefix_drop_lens):
            raise ValueError("batch_sequences and prefix_drop_lens must have the same length")
        texts = []
        images_by_sample: List[List[Image.Image]] = []
        flat_images: List[Image.Image] = []
        for sequence, prompt_template in zip(batch_sequences, prompt_templates):
            text, sample_images = self.render_sequence(sequence, prompt_template)
            texts.append(text)
            flat_images.extend(sample_images)
            images_by_sample.append(sample_images)
        processor_kwargs: Dict[str, Any] = {
            "text": texts,
            "padding": False,
        }
        if len(flat_images) > 0:
            processor_kwargs["images"] = flat_images
        return (
            {
                "processor_kwargs": processor_kwargs,
                "prefix_drop_lens": [int(length) for length in prefix_drop_lens],
            },
            {"images_by_sample": images_by_sample},
        )

    def _build_inputs_from_cond_batch(
        self,
        cond_batch: Sequence[Mapping[str, Any]],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if not isinstance(cond_batch, Sequence) or isinstance(cond_batch, (str, bytes, Mapping)):
            raise ValueError("MultimodalFeaturePreprocessor expects a collated list of condition dictionaries")
        if len(cond_batch) == 0:
            raise ValueError("MultimodalFeaturePreprocessor received an empty condition batch")

        batch_sequences: List[List[MultimodalItem]] = []
        prompt_templates: List[str] = []
        prefix_drop_lens: List[int] = []
        for sample in cond_batch:
            if not isinstance(sample, Mapping) or "sequences" not in sample:
                raise ValueError("MultimodalFeaturePreprocessor expects each cond sample to contain 'sequences'")
            if sample.get("point_cloud") is not None:
                raise NotImplementedError("TODO: point-cloud conditioning is not connected to the training pipeline")
            resolved_prompt = resolve_prompt_template(
                sample.get("mllm_prompt_template", None),
                sample.get("system_prompt", sample.get("mllm_system_prompt", None)),
            )
            batch_sequences.append(list(sample["sequences"]))
            prompt_templates.append(resolved_prompt.template)
            prefix_drop_lens.append(self.prefix_drop_len(resolved_prompt, drop_mllm_prefix=self.drop_mllm_prefix))
        return self.build_inputs(batch_sequences, prompt_templates, prefix_drop_lens)

    def preprocess(
        self,
        cond_batch: Sequence[Mapping[str, Any]],
    ) -> MultimodalPreprocessed:
        if not isinstance(cond_batch, Sequence) or isinstance(cond_batch, (str, bytes, Mapping)):
            raise ValueError("MultimodalFeaturePreprocessor expects a collated list of condition dictionaries")
        items = []
        for sample in cond_batch:
            qwen_input, dino_input = self._build_inputs_from_cond_batch([sample])
            # Shared across this sample's two encoders and preserved by worker serialization.
            dino_input["source_token"] = uuid.uuid4().hex
            dino_input["resize_only"] = sample.get("dino_resize_only", False)
            crops = sample.get("image_crop_boxes")
            if crops is not None:
                images = qwen_input["processor_kwargs"].get("images", [])
                if len(crops) != len(images):
                    raise ValueError("Image crop boxes must align with prompt images")
                if any(sample.get(f"{branch}_image_sizes") is None for branch in ("mllm", "dino")):
                    raise ValueError("Native image crop boxes require explicit MLLM and DINO sizes")
                qwen_input["image_crop_boxes"] = crops
                dino_input["image_crop_boxes"] = crops
            mllm_sizes = sample.get("mllm_image_sizes")
            if mllm_sizes is not None:
                images = qwen_input["processor_kwargs"].get("images", [])
                if len(mllm_sizes) != len(images):
                    raise ValueError("MLLM per-image sizes must align with prompt images")
                if any(len(size) != 2 or any(
                    isinstance(value, (bool, np.bool_)) or int(value) != value
                    or value <= 0 or value % 32 for value in size
                ) for size in mllm_sizes):
                    raise ValueError("MLLM image sizes must be positive H/W multiples of 32")
                qwen_input["source_images"] = images
                qwen_input["processor_kwargs"]["images"] = [
                    fit_image(image, tuple(size), crop)
                    for image, size, crop in zip(
                        images, mllm_sizes, [None] * len(images) if crops is None else crops,
                    )
                ]
                qwen_input["processor_kwargs"]["do_resize"] = False
                qwen_input["image_sizes"] = mllm_sizes
            image_size = sample.get("dino_image_size")
            has_images = any(dino_input["images_by_sample"])
            if has_images and image_size is None and self.dino_dynamic_resolution:
                latent_resolution = sample.get("latent_resolution")
                if latent_resolution is None:
                    raise ValueError("Dynamic DINO resolution requires latent_resolution for image-bearing samples")
                image_size = select_dino_image_size(
                    latent_resolution, patch_size=int(self.dino.config.patch_size), rng=None,
                )
            dino_input["dino_image_size"] = image_size
            image_sizes = sample.get("dino_image_sizes")
            if image_sizes is not None:
                dino_input["dino_image_sizes"] = image_sizes
            dino = self.dino.preprocess(dino_input)
            raw_positions = sample.get("spatial_image_positions")
            has_spatial = isinstance(raw_positions, (list, tuple)) and any(p is not None for p in raw_positions)
            spatial_dino = None
            if has_spatial:
                spatial_sizes = sample.get("spatial_dino_image_sizes")
                spatial_size = sample.get("spatial_dino_image_size")
                if spatial_size is None and self.spatial_dino_dynamic_resolution:
                    spatial_size = select_dino_image_size(
                        sample.get("latent_resolution"), patch_size=int(self.dino.config.patch_size), rng=None,
                    )
                if spatial_size is None:
                    spatial_size = self.spatial_dino_image_size
                # Both inputs originate from the same cropped images. Reuse the
                # semantic pass only when the preprocessing sizes are identical.
                if spatial_sizes is not None:
                    if spatial_sizes != image_sizes:
                        spatial_dino = self.dino.preprocess({
                            **dino_input, "dino_image_sizes": spatial_sizes,
                            "dino_image_size": spatial_size,
                        })
                elif spatial_size is not None and (
                    image_sizes is not None or spatial_size != (image_size or self.dino.dino_image_size)
                ):
                    spatial_dino = self.dino.preprocess({
                        **dino_input, "dino_image_size": spatial_size,
                        "dino_image_sizes": None,
                    })
            positions, masks = _validate_image_positions(
                raw_positions,
                sample.get("spatial_image_position_masks"),
                (spatial_dino or dino).metadata,
            )
            items.append(MultimodalPreprocessedItem(
                qwen=self.qwen.preprocess(qwen_input),
                dino=dino,
                point_cloud=sample.get("point_cloud"),
                image_positions=positions,
                image_position_masks=masks,
                spatial_dino=spatial_dino,
            ))
        return items

class MultimodalFeatureExtractor(nn.Module):
    """Extract frozen Qwen/DINO features and carry independent spatial patch grids."""

    _DTYPES = DTYPES

    def __init__(
        self,
        mllm_model_name: str = "Qwen/Qwen3-VL-2B-Instruct",
        dino_model_name: str = "facebook/dinov3-vitl16-pretrain-lvd1689m",
        dtype: str = "bf16",
        mllm_num_layers: int = 1,
        mllm_layer_indices: Optional[Sequence[int]] = None,
        dino_num_layers: int = 1,
        dino_layer_indices: Optional[Sequence[int]] = None,
        dino_patch_tokens_only: bool = True,
        mllm_attn_implementation: Optional[str] = None,
        dino_attn_implementation: Optional[str] = None,
        compile: bool = False,
        compile_mode: str = "default",
        compile_mllm: bool = True,
        compile_dino: bool = True,
        freeze: bool = True,
        dino_max_batch_tokens: int = 65536,
    ):
        super().__init__()
        _schedule_dino_requests([], dino_max_batch_tokens)
        self.mllm_model_name = mllm_model_name
        self.dino_model_name = dino_model_name
        self.qwen = _Qwen3VLExtractor(
            model_name=mllm_model_name,
            dtype=dtype,
            num_layers=mllm_num_layers,
            layer_indices=mllm_layer_indices,
            attn_implementation=mllm_attn_implementation,
            compile=compile and compile_mllm,
            compile_mode=compile_mode,
            freeze=freeze,
        )
        self.dino = _DinoV3Extractor(
            model_name=dino_model_name,
            dtype=dtype,
            num_layers=dino_num_layers,
            layer_indices=dino_layer_indices,
            patch_tokens_only=dino_patch_tokens_only,
            attn_implementation=dino_attn_implementation,
            compile=compile and compile_dino,
            compile_mode=compile_mode,
            freeze=freeze,
            max_batch_tokens=dino_max_batch_tokens,
        )
        self.mllm_layer_indices = self.qwen.layer_indices
        self.dino_layer_indices = self.dino.layer_indices
        self.mllm_context_dim = self.qwen.context_dim
        self.dino_feature_dim = int(self.dino.model.config.hidden_size) * len(self.dino_layer_indices)

    @staticmethod
    def _combine_cu_seqlens(seqlens: torch.Tensor) -> torch.Tensor:
        return F.pad(seqlens.cumsum(dim=0), (1, 0), value=0).to(torch.int32)

    @staticmethod
    def _cat_existing(values: Sequence[Optional[torch.Tensor]]) -> Optional[torch.Tensor]:
        present = [value for value in values if value is not None]
        return torch.cat(present, dim=0).contiguous() if present else None

    @classmethod
    def _cat_qwen_input(
        cls,
        items: Sequence[MultimodalPreprocessedItem],
        key: str,
    ) -> Optional[torch.Tensor]:
        return cls._cat_existing([item.qwen.inputs.get(key) for item in items])

    @classmethod
    def _collate_image_vision_inputs(
        cls,
        items: Sequence[MultimodalPreprocessedItem],
    ) -> Optional[Dict[str, torch.Tensor]]:
        vision_inputs = [
            item.qwen.image_vision_inputs
            for item in items
            if item.qwen.image_vision_inputs is not None
        ]
        if not vision_inputs:
            return None

        cu_segments = torch.cat([
            value["cu_seqlens"][1:] - value["cu_seqlens"][:-1]
            for value in vision_inputs
        ], dim=0).to(torch.int32)
        return {
            "bilinear_indices": torch.cat([value["bilinear_indices"] for value in vision_inputs], dim=1).contiguous(),
            "bilinear_weights": torch.cat([value["bilinear_weights"] for value in vision_inputs], dim=1).contiguous(),
            "position_ids": torch.cat([value["position_ids"] for value in vision_inputs], dim=0).contiguous(),
            "cu_seqlens": cls._combine_cu_seqlens(cu_segments),
        }

    @staticmethod
    def _positive_items(preprocessed: MultimodalPreprocessed) -> Tuple[List[int], List[MultimodalPreprocessedItem]]:
        if not isinstance(preprocessed, list):
            raise TypeError(f"MultimodalFeatureExtractor expects a list of preprocessed items, got {type(preprocessed).__name__}")
        positive_indices = [index for index, item in enumerate(preprocessed) if item is not None]
        positive_items = [preprocessed[index] for index in positive_indices]
        return positive_indices, positive_items

    def _collate_qwen(self, items: Sequence[MultimodalPreprocessedItem]) -> QwenPreprocessedBatch:
        input_ids = self._cat_qwen_input(items, "input_ids")
        seqlens = torch.tensor(
            [int(item.qwen.inputs["seqlen"]) for item in items],
            dtype=torch.int32,
            device=input_ids.device,
        )
        inputs: Dict[str, Any] = {
            "input_ids": input_ids,
            "seqlens": seqlens,
            "cu_seqlens": self._combine_cu_seqlens(seqlens),
            "max_seqlen": int(seqlens.max().item()) if seqlens.numel() else 0,
            "batch_size": int(seqlens.shape[0]),
        }

        for key in ("pixel_values", "image_grid_thw"):
            value = self._cat_qwen_input(items, key)
            if value is not None:
                inputs[key] = value

        return QwenPreprocessedBatch(
            inputs=inputs,
            prefix_drop_lens=[length for item in items for length in item.qwen.prefix_drop_lens],
            image_vision_inputs=self._collate_image_vision_inputs(items),
            position_ids=torch.cat([item.qwen.position_ids for item in items], dim=1).contiguous(),
            image_metadata=(
                [
                    entry for item in items
                    for entry in (
                        item.qwen.image_metadata if item.qwen.image_metadata is not None
                        else [None] * sum(item.dino.image_counts)
                    )
                ] if any(item.qwen.image_metadata is not None for item in items) else None
            ),
        )

    def _plan_dino_requests(
        self, preprocessed: MultimodalPreprocessed, states: Sequence[str],
    ) -> Tuple[
        List[Tuple[torch.Tensor, Tuple[int, int], Dict[str, Any]]],
        Dict[Tuple[str, int], List[Optional[int]]], int,
    ]:
        requests, lanes, seen = [], {}, {}
        dedup_count = 0
        for sample_index, item in enumerate(preprocessed):
            if item is None or states[sample_index] == "uncond":
                continue
            branches = []
            converted = {}
            if states[sample_index] in ("both", "semantic_only"):
                branches.append(("semantic", item.dino))
            if states[sample_index] in ("both", "spatial_only") and (
                item.spatial_dino is not None or any(p is not None for p in item.image_positions or ())
            ):
                branches.append(("spatial", item.spatial_dino or item.dino))
            for branch, dino in branches:
                lane = []
                if id(dino) not in converted:
                    converted[id(dino)] = _dino_image_requests(dino, int(self.dino.model.config.patch_size))
                image_requests = converted[id(dino)]
                positions, masks = item.image_positions, item.image_position_masks
                aligned_positions = (
                    isinstance(positions, (list, tuple)) and isinstance(masks, (list, tuple))
                    and len(positions) == len(masks) == len(image_requests)
                )
                for image_index, request in enumerate(image_requests):
                    _pixels, grid, meta = request
                    provenance = meta.get("_dino_reuse_key")
                    key = (sample_index, grid, provenance) if provenance is not None else (
                        sample_index, grid, id(dino), image_index,
                    )
                    if branch == "spatial" and key not in seen and (
                        (positions is None and masks is None)
                        or (aligned_positions and positions[image_index] is None and masks[image_index] is None)
                    ):
                        lane.append(None)
                        continue
                    if key not in seen:
                        seen[key] = len(requests)
                        requests.append(request)
                    else:
                        dedup_count += 1
                    lane.append(seen[key])
                lanes[branch, sample_index] = lane
        return requests, lanes, dedup_count

    @staticmethod
    def _condition_states(preprocessed: MultimodalPreprocessed, condition_states: Optional[Sequence[str]]) -> List[str]:
        if any(item is not None and item.point_cloud is not None for item in preprocessed):
            raise NotImplementedError("TODO: point-cloud conditioning is not connected to the training pipeline")
        states = ["both"] * len(preprocessed) if condition_states is None else list(condition_states)
        if len(states) != len(preprocessed) or any(
            state not in ("both", "semantic_only", "spatial_only", "uncond") for state in states
        ):
            raise ValueError("condition_states must specify one valid CFG state per sample")
        return states

    @torch.no_grad()
    def compute(
        self,
        preprocessed: MultimodalPreprocessed,
        *,
        condition_states: Optional[Sequence[str]] = None,
    ) -> MultimodalFeatureExtractorOutput:
        positive_indices, _items = self._positive_items(preprocessed)
        states = self._condition_states(preprocessed, condition_states)
        self.dino.last_diagnostics = {}
        semantic_indices = [index for index in positive_indices if states[index] in ("both", "semantic_only")]
        global_context: List[Optional[torch.Tensor]] = [None] * len(preprocessed)
        image_features: List[Optional[List[torch.Tensor]]] = [None] * len(preprocessed)
        image_metadata: List[Optional[List[Dict[str, Any]]]] = [None] * len(preprocessed)
        image_positions: List[Optional[List[Optional[torch.Tensor]]]] = [None] * len(preprocessed)
        image_position_masks: List[Optional[List[Optional[torch.Tensor]]]] = [None] * len(preprocessed)
        point_clouds: List[Optional[torch.Tensor]] = [None] * len(preprocessed)
        spatial_image_features: List[Optional[List[Optional[torch.Tensor]]]] = [None] * len(preprocessed)
        spatial_image_metadata: List[Optional[List[Dict[str, Any]]]] = [None] * len(preprocessed)
        if semantic_indices:
            semantic_items = [preprocessed[index] for index in semantic_indices]
            qwen_preprocessed = self._collate_qwen(semantic_items)
            positive_global_context = self.qwen.compute(qwen_preprocessed)
            if len(positive_global_context) != len(semantic_indices):
                raise ValueError("Extractor outputs must align with the non-dropped samples")
            for out_index, sample_index in enumerate(semantic_indices):
                global_context[sample_index] = positive_global_context[out_index]
        requests, lanes, dedup_count = self._plan_dino_requests(preprocessed, states)
        flat_features, flat_metadata = (
            self.dino.compute_requests(requests, dedup_count=dedup_count) if requests else ([], [])
        )
        for (branch, index), lane in lanes.items():
            source = preprocessed[index].spatial_dino or preprocessed[index].dino
            features = [flat_features[i] if i is not None else None for i in lane]
            metadata = [
                flat_metadata[i] if i is not None else self.dino._validate_feature_metadata(
                    source.grids[image_index], source.metadata[image_index] if source.metadata else {},
                )
                for image_index, i in enumerate(lane)
            ]
            if branch == "semantic":
                image_features[index], image_metadata[index] = features, metadata
            elif lanes.get(("semantic", index)) == lane:
                spatial_image_features[index], spatial_image_metadata[index] = image_features[index], image_metadata[index]
            else:
                spatial_image_features[index], spatial_image_metadata[index] = features, metadata
        for sample_index in positive_indices:
            state = states[sample_index]
            if state == "uncond":
                continue
            item = preprocessed[sample_index]
            if state == "spatial_only":
                global_context[sample_index] = torch.empty(
                    (0, self.mllm_context_dim), device=self.qwen.device,
                    dtype=self.qwen.mllm_model.dtype,
                )
                image_features[sample_index], image_metadata[sample_index] = [], []
            if state == "semantic_only":
                image_positions[sample_index] = [None] * len(image_metadata[sample_index])
                image_position_masks[sample_index] = [None] * len(image_metadata[sample_index])
                continue
            spatial_features = spatial_image_features[sample_index]
            spatial_metadata = spatial_image_metadata[sample_index]
            if state == "spatial_only" and spatial_features is None:
                image_positions[sample_index], image_position_masks[sample_index] = [], []
                continue
            if spatial_features is None:
                spatial_features = image_features[sample_index]
                spatial_metadata = image_metadata[sample_index]
            image_positions[sample_index], image_position_masks[sample_index] = _validate_image_positions(
                item.image_positions,
                item.image_position_masks,
                spatial_metadata,
                spatial_features,
            )
            if any(points is not None for points in image_positions[sample_index]):
                spatial_image_features[sample_index] = spatial_features
                spatial_image_metadata[sample_index] = spatial_metadata
            else:
                spatial_image_features[sample_index] = None
                spatial_image_metadata[sample_index] = None
        return MultimodalFeatureExtractorOutput(
            global_context=global_context,
            image_features=image_features,
            image_feature_metadata=image_metadata,
            image_positions=image_positions,
            image_position_masks=image_position_masks,
            point_clouds=point_clouds,
            spatial_image_features=spatial_image_features,
            spatial_image_feature_metadata=spatial_image_metadata,
        )


@torch.no_grad()
def encode_conditions(
    extractor: MultimodalFeatureExtractor,
    preprocessed: MultimodalPreprocessed,
    device: torch.device,
    *,
    condition_states: Optional[Sequence[str]] = None,
) -> List[Optional[Dict[str, Any]]]:
    """Encode retained branches and assemble the denoiser's condition mappings."""
    states = extractor._condition_states(preprocessed, condition_states)
    inputs = [
        item.to(
            device, non_blocking=True,
            semantic=state in ("both", "semantic_only"),
            spatial=state in ("both", "spatial_only") and (
                any(points is not None for points in item.image_positions or ())
                or any(mask is not None for mask in item.image_position_masks or ())
            ),
        ) if item is not None and state != "uncond" else None
        for item, state in zip(preprocessed, states)
    ]
    output = extractor.compute(inputs, condition_states=states)
    conditions = []
    for index, state in enumerate(states):
        context = output.global_context[index]
        if context is None:
            conditions.append(None)
            continue
        images = output.image_features[index]
        metadata = output.image_feature_metadata[index]
        dino = (
            torch.cat(images) if images
            else context.new_empty((0, extractor.dino_feature_dim))
        )
        condition = {
            "mllm_context": context,
            "dino_context": dino,
            "dino_metadata": [dict(item) for item in metadata] if metadata else [],
        }
        if state != "semantic_only":
            condition.update(pack_spatial_dino_condition(
                output, index, feature_dim=extractor.dino_feature_dim,
            ))
        conditions.append(condition)
    return conditions
