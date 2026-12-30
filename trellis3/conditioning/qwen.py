"""Qwen3-VL CPU preprocessing and frozen vision/language extraction."""
from dataclasses import dataclass
import importlib
import itertools
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn

from ..utils.image_utils import cover_crop_mapping, fit_image
from .common import (
    DTYPES, _apply_rotary_pos_emb, _compile_feature_function,
    _select_late_evenly_spaced_layers,
)
from .types import QwenPreprocessedBatch, QwenPreprocessedItem


@dataclass(frozen=True)
class _QwenVisionHelpers:
    get_bilinear_indices_and_weights: Callable[..., Tuple[torch.Tensor, torch.Tensor]]
    get_position_ids: Callable[..., torch.Tensor]
    get_cu_seqlens: Callable[..., torch.Tensor]


def _load_qwen_vision_helpers() -> _QwenVisionHelpers:
    try:
        module = importlib.import_module("transformers.models.qwen3_vl.modeling_qwen3_vl")
        return _QwenVisionHelpers(
            get_bilinear_indices_and_weights=module.get_vision_bilinear_indices_and_weights,
            get_position_ids=module.get_vision_position_ids,
            get_cu_seqlens=module.get_vision_cu_seqlens,
        )
    except (ImportError, AttributeError) as error:
        raise ImportError(
            "Qwen3-VL vision helper functions are required. "
            "Install a transformers version with Qwen3-VL support."
        ) from error


class Qwen3VLFeaturePreprocessor:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-VL-2B-Instruct",
        image_size: int = 384,
    ):
        from transformers import AutoConfig, AutoProcessor

        self.model_name = model_name
        self.image_size = int(image_size)
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            min_pixels=self.image_size * self.image_size,
            max_pixels=self.image_size * self.image_size,
        )
        self.config = AutoConfig.from_pretrained(model_name)
        self.helpers = _load_qwen_vision_helpers()
        vision_config = getattr(self.config, "vision_config", None)
        if vision_config is None:
            raise ValueError("Qwen3-VL config must contain vision_config")
        self.spatial_merge_size = int(vision_config.spatial_merge_size)
        self.num_grid_per_side = int(int(vision_config.num_position_embeddings) ** 0.5)

    def preprocess_vision(self, image_grid_thw: torch.Tensor) -> Dict[str, torch.Tensor]:
        bilinear_indices, bilinear_weights = self.helpers.get_bilinear_indices_and_weights(
            image_grid_thw,
            num_grid_per_side=self.num_grid_per_side,
            spatial_merge_size=self.spatial_merge_size,
        )
        position_ids = self.helpers.get_position_ids(image_grid_thw, self.spatial_merge_size)
        cu_seqlens = self.helpers.get_cu_seqlens(image_grid_thw)
        return {
            "bilinear_indices": bilinear_indices,
            "bilinear_weights": bilinear_weights,
            "position_ids": position_ids,
            "cu_seqlens": cu_seqlens,
        }

    @staticmethod
    def _get_llm_vision_position_ids(
        start_position: int,
        grid_thw: Union[Sequence[int], torch.Tensor],
        temp_merge_size: int = 1,
        spatial_merge_size: int = 1,
        time_interval: int = 1,
        device: Optional[Union[str, torch.device]] = None,
    ) -> torch.Tensor:
        llm_grid_t = int(grid_thw[0].item() if isinstance(grid_thw, torch.Tensor) else grid_thw[0]) // int(temp_merge_size)
        llm_grid_h = int(grid_thw[1].item() if isinstance(grid_thw, torch.Tensor) else grid_thw[1]) // int(spatial_merge_size)
        llm_grid_w = int(grid_thw[2].item() if isinstance(grid_thw, torch.Tensor) else grid_thw[2]) // int(spatial_merge_size)

        position_temporal = torch.arange(llm_grid_t, device=device) * time_interval
        position_width = torch.arange(llm_grid_w, device=device) + start_position
        position_height = torch.arange(llm_grid_h, device=device) + start_position
        position_width = position_width.repeat(llm_grid_h * llm_grid_t)
        position_height = position_height.repeat_interleave(llm_grid_w).repeat(llm_grid_t)
        position_temporal = position_temporal.repeat_interleave(llm_grid_h * llm_grid_w) + start_position
        return torch.stack([position_temporal, position_height, position_width], dim=0)

    @staticmethod
    def _to_tensor(value: Any, *, dtype: Optional[torch.dtype] = None) -> Any:
        if value is None:
            return None
        tensor = torch.as_tensor(value)
        return tensor.to(dtype=dtype) if dtype is not None else tensor

    @staticmethod
    def _sequence_rows(value: Any, *, dtype: torch.dtype, name: str) -> List[torch.Tensor]:
        if isinstance(value, torch.Tensor):
            if value.ndim != 1:
                raise ValueError(f"Qwen preprocessor expected padding=False row-list for {name}, got tensor shape {tuple(value.shape)}")
            return [value.to(dtype=dtype)]
        rows = list(value)
        if rows and isinstance(rows[0], (int, np.integer)):
            rows = [rows]
        out = []
        for row in rows:
            tensor = torch.as_tensor(row, dtype=dtype)
            if tensor.ndim != 1:
                raise ValueError(f"Qwen preprocessor expected 1D rows for {name}, got row shape {tuple(tensor.shape)}")
            out.append(tensor)
        return out

    def get_packed_rope_index(
        self,
        input_id_rows: Sequence[torch.Tensor],
        token_type_rows: Sequence[torch.Tensor],
        image_grid_thw: Optional[torch.LongTensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(input_id_rows) != len(token_type_rows):
            raise ValueError("Qwen packed RoPE rows require matching input_ids and mm_token_type_ids row counts")
        image_grids = iter(image_grid_thw) if image_grid_thw is not None else None
        position_pieces = []
        mrope_position_deltas = []
        for batch_idx, current_input_ids in enumerate(input_id_rows):
            input_token_type = token_type_rows[batch_idx]
            if int(current_input_ids.numel()) != int(input_token_type.numel()):
                raise ValueError(
                    f"Qwen packed RoPE row {batch_idx} has {current_input_ids.numel()} input_ids "
                    f"but {input_token_type.numel()} token_type_ids"
                )

            input_type_group = []
            for modality_type, group in itertools.groupby(enumerate(input_token_type.tolist()), lambda x: x[1]):
                group = list(group)
                start_index = group[0][0]
                end_index = group[-1][0] + 1
                input_type_group.append((int(modality_type), start_index, end_index))

            current_pos = 0
            llm_pos_ids_list = []
            for modality_type, start_idx, end_idx in input_type_group:
                if modality_type == 0:
                    text_len = end_idx - start_idx
                    llm_pos_ids_list.append(
                        torch.arange(text_len, device=current_input_ids.device).view(1, -1).expand(3, -1) + current_pos
                    )
                    current_pos += text_len
                else:
                    if modality_type != 1:
                        raise ValueError("Qwen conditioning supports only text and images")
                    if image_grids is None:
                        raise ValueError("Missing image_grid_thw for Qwen image tokens")
                    grid_thw = next(image_grids)
                    vision_position_ids = self._get_llm_vision_position_ids(
                        current_pos,
                        grid_thw,
                        1,
                        self.spatial_merge_size,
                        device=current_input_ids.device,
                    )
                    llm_pos_ids_list.append(vision_position_ids)
                    current_pos += max(int(grid_thw[1].item()), int(grid_thw[2].item())) // self.spatial_merge_size

            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
            position_pieces.append(llm_positions)
            mrope_position_deltas.append(llm_positions.max() + 1 - len(current_input_ids))
        position_ids = torch.cat(position_pieces, dim=1).contiguous()
        mrope_position_deltas = torch.tensor(mrope_position_deltas, device=position_ids.device).unsqueeze(1)
        return position_ids, mrope_position_deltas

    @staticmethod
    def _packed_text_position_ids(
        seqlens: torch.Tensor,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        pieces = [
            torch.arange(int(seqlen), dtype=dtype, device=device)
            for seqlen in seqlens.tolist()
        ]
        if pieces:
            positions = torch.cat(pieces, dim=0)
        else:
            positions = torch.empty((0,), dtype=dtype, device=device)
        return positions.view(1, -1).expand(3, -1).contiguous()

    def _pack_language_inputs(
        self,
        inputs: Dict[str, Any],
        position_ids: Optional[torch.Tensor],
    ) -> Tuple[Dict[str, Any], torch.Tensor]:
        raw_input_ids = inputs.get("input_ids")
        if raw_input_ids is None:
            raise ValueError("Qwen processor output must contain input_ids")
        input_id_rows = self._sequence_rows(raw_input_ids, dtype=torch.long, name="input_ids")

        packed_ids = []
        for row in input_id_rows:
            packed_ids.append(row)
        if len(packed_ids) != 1:
            raise ValueError(f"QwenPreprocessed is per-item and expects one row, got {len(packed_ids)} rows")

        input_ids = torch.cat(packed_ids, dim=0).contiguous()
        seqlen = int(input_ids.numel())

        packed_inputs = {}
        for key, value in inputs.items():
            if key in {"input_ids", "attention_mask", "mm_token_type_ids"}:
                continue
            packed_inputs[key] = self._to_tensor(value)
        packed_inputs["input_ids"] = input_ids
        packed_inputs["seqlen"] = seqlen

        if position_ids is None:
            packed_position_ids = self._packed_text_position_ids(
                torch.tensor([seqlen], dtype=torch.int32, device=input_ids.device),
                dtype=input_ids.dtype,
                device=input_ids.device,
            )
        else:
            packed_position_ids = position_ids.contiguous()
        return packed_inputs, packed_position_ids

    def _rectangular_processor_inputs(self, qwen_input):
        kwargs = dict(qwen_input["processor_kwargs"])
        target_sizes = qwen_input.get("image_sizes")
        if target_sizes is None:
            return kwargs, None, None
        patch_size = int(self.processor.image_processor.patch_size)
        factor = patch_size * self.spatial_merge_size
        if patch_size <= 0 or self.spatial_merge_size <= 0:
            raise ValueError("Qwen processor patch and merge sizes must be positive")
        images = kwargs.get("images", [])
        if len(images) != len(target_sizes):
            raise ValueError("Qwen rectangular target sizes must align with images")
        source_images = qwen_input.get("source_images", images)
        if len(source_images) != len(images):
            raise ValueError("Qwen source images must align with target images")
        crops = qwen_input.get("image_crop_boxes", [None] * len(images))
        if len(crops) != len(images):
            raise ValueError("Qwen crop boxes must align with target images")
        fitted_images, processor_sizes, metadata = [], [], []
        for image, source, required_crop, (height, width) in zip(images, source_images, crops, target_sizes):
            if image.size != (width, height):
                raise ValueError("Qwen rectangular input must already match its augmentation target")
            processor_h = ((height + factor - 1) // factor) * factor
            processor_w = ((width + factor - 1) // factor) * factor
            if (processor_h, processor_w) == (height, width):
                fitted = image
            else:
                fitted = fit_image(source, (processor_h, processor_w), required_crop)
            scale, offset, crop = cover_crop_mapping(
                (source.height, source.width), (processor_h, processor_w), required_crop,
            )
            fitted_images.append(fitted)
            processor_sizes.append((processor_h, processor_w))
            metadata.append({
                "augmentation_size": [height, width],
                "processor_size": [processor_h, processor_w],
                "processor_factor": factor,
                "processor_padding": [0, 0, 0, 0],
                "source_size": [source.height, source.width],
                "source_crop_bbox": list(crop),
                "source_padding": [max(0, -crop[0]), max(0, -crop[1]),
                                   max(0, crop[2] - source.width), max(0, crop[3] - source.height)],
                "resize_scale": scale,
                "resize_offset": list(offset),
            })
        kwargs.update(images=fitted_images, do_resize=False)
        return kwargs, processor_sizes, metadata

    def preprocess(self, qwen_input: Dict[str, Any]) -> QwenPreprocessedItem:
        if qwen_input["processor_kwargs"].get("videos") is not None:
            raise ValueError("Qwen conditioning supports only text and images")
        processor_kwargs, expected_sizes, image_metadata = self._rectangular_processor_inputs(qwen_input)
        inputs = dict(self.processor(**processor_kwargs))
        if any(inputs.get(key) is not None for key in ("pixel_values_videos", "video_grid_thw")):
            raise ValueError("Qwen conditioning supports only text and images")
        image_grid_thw = inputs.get("image_grid_thw")
        image_grid_thw = self._to_tensor(image_grid_thw, dtype=torch.long)
        if image_grid_thw is not None:
            inputs["image_grid_thw"] = image_grid_thw
        if expected_sizes is not None:
            patch_size = int(self.processor.image_processor.patch_size)
            expected_grid = torch.tensor(
                [[1, height // patch_size, width // patch_size] for height, width in expected_sizes],
                dtype=torch.long,
            )
            if image_grid_thw is None or not torch.equal(image_grid_thw.cpu(), expected_grid):
                raise ValueError("Qwen image_grid_thw does not match requested rectangular image sizes")
        image_vision_inputs = self.preprocess_vision(image_grid_thw) if image_grid_thw is not None else None
        position_ids = None
        input_ids = inputs.get("input_ids")
        mm_token_type_ids = inputs.get("mm_token_type_ids")
        if image_grid_thw is not None:
            if input_ids is None or mm_token_type_ids is None:
                raise ValueError("Qwen visual preprocessing requires input_ids and mm_token_type_ids")
            input_id_rows = self._sequence_rows(input_ids, dtype=torch.long, name="input_ids")
            token_type_rows = self._sequence_rows(mm_token_type_ids, dtype=torch.long, name="mm_token_type_ids")
            if expected_sizes is not None:
                expected_tokens = int(image_grid_thw.prod(dim=-1).sum()) // self.spatial_merge_size ** 2
                actual_tokens = sum(int((row == 1).sum()) for row in token_type_rows)
                if actual_tokens != expected_tokens:
                    raise ValueError("Qwen image placeholder count does not match rectangular image grids")
            position_ids, _rope_deltas = self.get_packed_rope_index(
                input_id_rows,
                token_type_rows,
                image_grid_thw=image_grid_thw,
            )
        inputs, position_ids = self._pack_language_inputs(inputs, position_ids)
        return QwenPreprocessedItem(
            inputs=inputs,
            prefix_drop_lens=[int(length) for length in qwen_input["prefix_drop_lens"]],
            image_vision_inputs=image_vision_inputs,
            position_ids=position_ids,
            image_metadata=image_metadata,
        )

class _Qwen3VLVisionExtractor(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        compile: bool = False,
        compile_mode: str = "default",
    ):
        super().__init__()
        object.__setattr__(self, "backbone", backbone)
        self._compiled_extract_vision_core = None
        if compile:
            self._compiled_extract_vision_core = _compile_feature_function(
                self._extract_vision_core_impl, compile_mode,
            )

    @property
    def device(self):
        return next(self.backbone.visual.parameters()).device

    def _extract_vision_core_impl(
        self,
        pixel_values: torch.Tensor,
        bilinear_indices: torch.Tensor,
        bilinear_weights: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> Any:
        visual = self.backbone.visual
        dummy_grid_thw = position_ids.new_empty((0, 3))
        return visual(
            pixel_values.type(visual.dtype),
            grid_thw=dummy_grid_thw,
            return_dict=True,
            bilinear_indices=bilinear_indices,
            bilinear_weights=bilinear_weights,
            position_ids=position_ids,
            cu_seqlens=cu_seqlens,
        )

    def compute(
        self,
        pixel_values: torch.Tensor,
        prepared: Dict[str, torch.Tensor],
    ) -> Any:
        vision_fn = self._compiled_extract_vision_core or self._extract_vision_core_impl
        return vision_fn(
            pixel_values,
            prepared["bilinear_indices"],
            prepared["bilinear_weights"],
            prepared["position_ids"],
            prepared["cu_seqlens"],
        )


class _Qwen3VLMLLMExtractor(nn.Module):
    def __init__(
        self,
        qwen_model: nn.Module,
        layer_indices: Sequence[int],
        attn_implementation: Optional[str] = None,
        compile: bool = False,
        compile_mode: str = "default",
    ):
        from ..modules.attention import normalize_backend

        super().__init__()
        object.__setattr__(self, "qwen_model", qwen_model)
        object.__setattr__(self, "backbone", getattr(qwen_model, "model", qwen_model))
        self.attn_implementation = normalize_backend(attn_implementation)
        self.layer_indices = tuple(int(index) for index in layer_indices)
        text_depth = _Qwen3VLExtractor.mllm_depth(qwen_model.config)
        self.final_layer_only = len(self.layer_indices) == 1 and self.layer_indices[0] == text_depth - 1
        self._compiled_language = None
        if compile:
            self._compiled_language = _compile_feature_function(self._extract_language_impl, compile_mode)

    def _causal_varlen_attention(
        self,
        module: nn.Module,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        from ..modules.attention import varlen_attention

        return varlen_attention(
            query_states, key_states, value_states, cu_seqlens, max_seqlen,
            backend=self.attn_implementation, causal=True, softmax_scale=float(module.scaling),
            dropout_p=0.0 if not module.training else float(module.attention_dropout),
        )

    @staticmethod
    def _deepstack_process(
        hidden_states: torch.Tensor,
        visual_pos_mask: torch.Tensor,
        visual_embeds: torch.Tensor,
    ) -> torch.Tensor:
        if visual_pos_mask is None:
            raise ValueError("visual_pos_mask is required when deepstack visual embeddings are provided")
        visual_pos_mask = visual_pos_mask.to(hidden_states.device)
        visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
        hidden_states = hidden_states.clone()
        hidden_states[visual_pos_mask, :] = hidden_states[visual_pos_mask, :] + visual_embeds
        return hidden_states

    def _self_attention(
        self,
        attention_module: nn.Module,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        total_tokens = hidden_states.shape[0]
        hidden_shape = (total_tokens, -1, attention_module.head_dim)
        query_states = attention_module.q_norm(attention_module.q_proj(hidden_states).view(hidden_shape))
        key_states = attention_module.k_norm(attention_module.k_proj(hidden_states).view(hidden_shape))
        value_states = attention_module.v_proj(hidden_states).view(hidden_shape)
        query_states, key_states = _apply_rotary_pos_emb(
            query_states,
            key_states,
            position_embeddings[0],
            position_embeddings[1],
        )
        attn_output = self._causal_varlen_attention(
            attention_module,
            query_states,
            key_states,
            value_states,
            cu_seqlens,
            max_seqlen,
        )
        attn_output = attn_output.reshape(total_tokens, -1).contiguous()
        return attention_module.o_proj(attn_output)

    def _decoder_layer(
        self,
        decoder_layer: nn.Module,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = decoder_layer.input_layernorm(hidden_states)
        hidden_states = self._self_attention(
            decoder_layer.self_attn,
            hidden_states,
            position_embeddings,
            cu_seqlens,
            max_seqlen,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = decoder_layer.post_attention_layernorm(hidden_states)
        hidden_states = decoder_layer.mlp(hidden_states)
        return residual + hidden_states

    def _extract_language_impl(
        self,
        *,
        position_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        visual_pos_masks: Optional[torch.Tensor],
        deepstack_visual_embeds: Optional[List[torch.Tensor]],
        seqlens: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not inputs_embeds.is_cuda:
            raise RuntimeError("Qwen MLLM extraction uses the varlen CUDA path and requires CUDA inputs")

        seqlens = seqlens.to(device=inputs_embeds.device, dtype=torch.int32)
        cu_seqlens = cu_seqlens.to(device=inputs_embeds.device, dtype=torch.int32)
        max_seqlen = int(max_seqlen)
        hidden_states = inputs_embeds
        if position_ids.ndim == 2:
            rope_position_ids = position_ids[1:] if position_ids.shape[0] == 4 else position_ids
        elif position_ids.ndim == 3 and position_ids.shape[0] == 4:
            rope_position_ids = position_ids[1:].reshape(3, -1)
        else:
            rope_position_ids = position_ids.reshape(position_ids.shape[0], -1)
        if rope_position_ids.shape[-1] != hidden_states.shape[0]:
            raise ValueError(
                f"Packed position_ids length {rope_position_ids.shape[-1]} does not match "
                f"packed inputs length {hidden_states.shape[0]}"
            )
        rope_position_ids = rope_position_ids.unsqueeze(1)
        visual_pos_mask_flat = None if visual_pos_masks is None else visual_pos_masks.to(hidden_states.device).reshape(-1)

        position_embeddings = self.backbone.language_model.rotary_emb(hidden_states.unsqueeze(0), rope_position_ids)
        position_embeddings = (position_embeddings[0].squeeze(0), position_embeddings[1].squeeze(0))

        selected_indices = set(self.layer_indices)
        last_selected = max(self.layer_indices)
        selected_layers: Dict[int, torch.Tensor] = {}
        for layer_index, decoder_layer in enumerate(self.backbone.language_model.layers):
            hidden_states = self._decoder_layer(
                decoder_layer,
                hidden_states,
                position_embeddings,
                cu_seqlens,
                max_seqlen,
            )
            if deepstack_visual_embeds is not None and layer_index < len(deepstack_visual_embeds):
                hidden_states = self._deepstack_process(
                    hidden_states,
                    visual_pos_mask_flat,
                    deepstack_visual_embeds[layer_index],
                )
            if not self.final_layer_only and layer_index in selected_indices:
                selected_layers[layer_index] = hidden_states
            if layer_index == last_selected:
                break

        if self.final_layer_only:
            return self.backbone.language_model.norm(hidden_states), seqlens

        if len(selected_layers) == 0:
            raise RuntimeError("No Qwen MLLM layers were selected")
        return torch.cat([selected_layers[layer_index] for layer_index in self.layer_indices], dim=-1), seqlens

    @staticmethod
    def _split_context(
        packed_context: torch.Tensor,
        seqlens: torch.Tensor,
        prefix_drop_lens: Sequence[int],
    ) -> List[torch.Tensor]:
        contexts = []
        start = 0
        for batch_index, seqlen in enumerate(seqlens.tolist()):
            end = start + int(seqlen)
            context = packed_context[start:end]
            drop_len = min(int(prefix_drop_lens[batch_index]), int(context.shape[0]))
            contexts.append(context[drop_len:].contiguous())
            start = end
        return contexts

    def compute(
        self,
        *,
        position_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        visual_pos_masks: Optional[torch.Tensor],
        deepstack_visual_embeds: Optional[List[torch.Tensor]],
        prefix_drop_lens: Sequence[int],
        seqlens: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> List[torch.Tensor]:
        language_fn = self._compiled_language or self._extract_language_impl
        packed_context, seqlens = language_fn(
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            seqlens=seqlens,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )
        return self._split_context(packed_context, seqlens, prefix_drop_lens)


class _Qwen3VLExtractor(nn.Module):
    _DTYPES = DTYPES

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-VL-2B-Instruct",
        dtype: str = "bf16",
        num_layers: int = 1,
        layer_indices: Optional[Sequence[int]] = None,
        attn_implementation: Optional[str] = None,
        compile: bool = False,
        compile_mode: str = "default",
        freeze: bool = True,
    ):
        from ..modules.attention import resolve_backend, transformers_backend

        super().__init__()
        if dtype not in self._DTYPES:
            raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {sorted(self._DTYPES)}")
        self.model_name = model_name
        torch_dtype = self._DTYPES[dtype]
        attn_impl = resolve_backend(attn_implementation, dtype=torch_dtype)
        self.mllm_model = self._load_model(model_name, torch_dtype, transformers_backend(attn_impl))
        self.mllm_model.eval()
        if freeze:
            self.mllm_model.requires_grad_(False)

        vision_config = getattr(self.mllm_model.config, "vision_config", None)
        if vision_config is None:
            raise ValueError("Qwen3-VL config must contain vision_config")
        depth = self.mllm_depth(self.mllm_model.config)
        self.layer_indices = _select_late_evenly_spaced_layers(depth, num_layers, layer_indices=layer_indices)
        self.final_layer_only = len(self.layer_indices) == 1 and self.layer_indices[0] == depth - 1
        backbone = getattr(self.mllm_model, "model", self.mllm_model)
        object.__setattr__(self, "backbone", backbone)
        self.vision = _Qwen3VLVisionExtractor(
            backbone,
            compile=compile,
            compile_mode=compile_mode,
        )
        self.mllm = _Qwen3VLMLLMExtractor(
            self.mllm_model,
            self.layer_indices,
            attn_implementation=attn_impl,
            compile=compile,
            compile_mode=compile_mode,
        )
        self.context_dim = self.hidden_size(self.mllm_model.config) * len(self.layer_indices)

    @staticmethod
    def _load_model(model_name: str, torch_dtype: torch.dtype, attn_implementation: str):
        try:
            from transformers import Qwen3VLForConditionalGeneration as ModelCls
        except ImportError as error:
            raise ImportError(
                "Qwen3-VL model classes are not available in this transformers install. "
                "Install a transformers version with Qwen3-VL support."
            ) from error
        return ModelCls.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
        )

    @staticmethod
    def text_config(config: Any) -> Any:
        return getattr(config, "text_config", config)

    @classmethod
    def mllm_depth(cls, config: Any) -> int:
        text_config = cls.text_config(config)
        depth = getattr(text_config, "num_hidden_layers", None)
        if depth is None:
            raise ValueError("Could not infer MLLM text depth from model config")
        return int(depth)

    @classmethod
    def hidden_size(cls, config: Any) -> int:
        text_config = cls.text_config(config)
        hidden_size = getattr(text_config, "hidden_size", None)
        if hidden_size is None:
            raise ValueError("Could not infer MLLM hidden size from model config")
        return int(hidden_size)

    @staticmethod
    def _output_get(outputs: Any, key: str) -> Any:
        if isinstance(outputs, Mapping):
            return outputs[key]
        if hasattr(outputs, key):
            return getattr(outputs, key)
        raise AttributeError(f"MLLM output has no field {key!r}")

    @staticmethod
    def _as_list_of_tensors(value: Any) -> List[torch.Tensor]:
        if value is None:
            return []
        if isinstance(value, torch.Tensor):
            return [value]
        return list(value)

    @property
    def device(self):
        return next(self.mllm_model.parameters()).device

    @torch.no_grad()
    def compute(self, preprocessed: QwenPreprocessedBatch) -> List[torch.Tensor]:
        inputs = preprocessed["inputs"]
        if any(inputs.get(key) is not None for key in ("pixel_values_videos", "video_grid_thw")):
            raise ValueError("Qwen conditioning supports only text and images")
        prefix_drop_lens = preprocessed["prefix_drop_lens"]
        image_vision_inputs = preprocessed.get("image_vision_inputs")
        position_ids = preprocessed.get("position_ids")
        input_ids = inputs["input_ids"]
        inputs_embeds = self.backbone.get_input_embeddings()(input_ids)

        image_mask = None
        deepstack_image_embeds = None

        pixel_values = inputs.get("pixel_values")
        if pixel_values is not None:
            if image_vision_inputs is None:
                raise ValueError("Qwen preprocessed input is missing image_vision_inputs")
            image_outputs = self.vision.compute(pixel_values, image_vision_inputs)
            image_embeds = self._as_list_of_tensors(self._output_get(image_outputs, "pooler_output"))
            deepstack_image_embeds = self._as_list_of_tensors(self._output_get(image_outputs, "deepstack_features"))
            image_embeds_cat = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask = input_ids == self.backbone.config.image_token_id
            inputs_embeds = inputs_embeds.clone()
            inputs_embeds[image_mask] = image_embeds_cat

        if position_ids is None:
            raise ValueError("Qwen preprocessed input is missing position_ids")
        return self.mllm.compute(
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            visual_pos_masks=image_mask,
            deepstack_visual_embeds=deepstack_image_embeds,
            prefix_drop_lens=prefix_drop_lens,
            seqlens=inputs["seqlens"],
            cu_seqlens=inputs["cu_seqlens"],
            max_seqlen=inputs["max_seqlen"],
        )
