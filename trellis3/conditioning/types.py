"""Transport types shared by CPU preprocessing and frozen GPU encoders."""
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from PIL import Image
import torch


MultimodalItem = Union[str, Image.Image, torch.Tensor, Mapping[str, Any]]


def _move_to_device(value: Any, device: torch.device, non_blocking: bool = False) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=non_blocking)
    if isinstance(value, dict):
        return {key: _move_to_device(item, device, non_blocking=non_blocking) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_to_device(item, device, non_blocking=non_blocking) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device, non_blocking=non_blocking) for item in value)
    return value


def _pin_memory(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.pin_memory()
    if isinstance(value, dict):
        return {key: _pin_memory(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_pin_memory(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_pin_memory(item) for item in value)
    return value


@dataclass
class QwenPreprocessedItem:
    inputs: Dict[str, Any]
    prefix_drop_lens: List[int]
    image_vision_inputs: Optional[Dict[str, torch.Tensor]]
    position_ids: torch.Tensor
    image_metadata: Optional[List[Dict[str, Any]]] = None

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def to(self, device: torch.device, non_blocking: bool = False) -> "QwenPreprocessedItem":
        return QwenPreprocessedItem(
            inputs=_move_to_device(self.inputs, device, non_blocking=non_blocking),
            prefix_drop_lens=self.prefix_drop_lens,
            image_vision_inputs=_move_to_device(self.image_vision_inputs, device, non_blocking=non_blocking),
            position_ids=_move_to_device(self.position_ids, device, non_blocking=non_blocking),
            image_metadata=self.image_metadata,
        )

    def pin_memory(self) -> "QwenPreprocessedItem":
        return QwenPreprocessedItem(
            inputs=_pin_memory(self.inputs),
            prefix_drop_lens=self.prefix_drop_lens,
            image_vision_inputs=_pin_memory(self.image_vision_inputs),
            position_ids=_pin_memory(self.position_ids),
            image_metadata=self.image_metadata,
        )


@dataclass
class DinoPreprocessedItem:
    """Packed patch pixels in prompt-image order, including empty image lists."""

    image_counts: List[int]
    metadata: List[Dict[str, Any]]
    patch_pixels: torch.Tensor
    grids: List[Tuple[int, int]]
    patch_size: int

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def to(self, device: torch.device, non_blocking: bool = False) -> "DinoPreprocessedItem":
        return DinoPreprocessedItem(
            image_counts=self.image_counts,
            metadata=self.metadata,
            patch_pixels=_move_to_device(self.patch_pixels, device, non_blocking=non_blocking),
            grids=self.grids,
            patch_size=self.patch_size,
        )

    def pin_memory(self) -> "DinoPreprocessedItem":
        return DinoPreprocessedItem(
            image_counts=self.image_counts,
            metadata=self.metadata,
            patch_pixels=_pin_memory(self.patch_pixels),
            grids=self.grids,
            patch_size=self.patch_size,
        )


@dataclass
class QwenPreprocessedBatch:
    inputs: Dict[str, Any]
    prefix_drop_lens: List[int]
    image_vision_inputs: Optional[Dict[str, torch.Tensor]]
    position_ids: torch.Tensor
    image_metadata: Optional[List[Optional[Dict[str, Any]]]] = None

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def to(self, device: torch.device, non_blocking: bool = False) -> "QwenPreprocessedBatch":
        return QwenPreprocessedBatch(
            inputs=_move_to_device(self.inputs, device, non_blocking=non_blocking),
            prefix_drop_lens=self.prefix_drop_lens,
            image_vision_inputs=_move_to_device(self.image_vision_inputs, device, non_blocking=non_blocking),
            position_ids=_move_to_device(self.position_ids, device, non_blocking=non_blocking),
            image_metadata=self.image_metadata,
        )

    def pin_memory(self) -> "QwenPreprocessedBatch":
        return QwenPreprocessedBatch(
            inputs=_pin_memory(self.inputs),
            prefix_drop_lens=self.prefix_drop_lens,
            image_vision_inputs=_pin_memory(self.image_vision_inputs),
            position_ids=_pin_memory(self.position_ids),
            image_metadata=self.image_metadata,
        )


@dataclass
class MultimodalPreprocessedItem:
    qwen: QwenPreprocessedItem
    dino: DinoPreprocessedItem
    point_cloud: Optional[torch.Tensor] = None
    # Raw patch-grid positions, excluding CLS/register tokens, in interleaved image order.
    image_positions: Optional[List[Optional[torch.Tensor]]] = None
    image_position_masks: Optional[List[Optional[torch.Tensor]]] = None
    # None reuses semantic DINO when positions are present, or skips spatial otherwise.
    spatial_dino: Optional[DinoPreprocessedItem] = None

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def to(
        self, device: torch.device, non_blocking: bool = False, *,
        semantic: bool = True, spatial: bool = True,
    ) -> "MultimodalPreprocessedItem":
        dino = self.dino
        if semantic or (spatial and (self.spatial_dino is None or self.spatial_dino is self.dino)):
            dino = dino.to(device, non_blocking=non_blocking)
        spatial_dino = self.spatial_dino
        if spatial_dino is self.dino:
            spatial_dino = dino
        elif spatial and spatial_dino is not None:
            spatial_dino = spatial_dino.to(device, non_blocking=non_blocking)
        return MultimodalPreprocessedItem(
            qwen=self.qwen.to(device, non_blocking=non_blocking) if semantic else self.qwen,
            dino=dino,
            point_cloud=_move_to_device(self.point_cloud, device, non_blocking=non_blocking)
            if spatial else self.point_cloud,
            image_positions=_move_to_device(self.image_positions, device, non_blocking=non_blocking)
            if spatial else self.image_positions,
            image_position_masks=_move_to_device(self.image_position_masks, device, non_blocking=non_blocking)
            if spatial else self.image_position_masks,
            spatial_dino=spatial_dino,
        )

    def pin_memory(self) -> "MultimodalPreprocessedItem":
        dino = self.dino.pin_memory()
        spatial_dino = self.spatial_dino
        if spatial_dino is self.dino:
            spatial_dino = dino
        elif spatial_dino is not None:
            spatial_dino = spatial_dino.pin_memory()
        return MultimodalPreprocessedItem(
            qwen=self.qwen.pin_memory(),
            dino=dino,
            point_cloud=_pin_memory(self.point_cloud),
            image_positions=_pin_memory(self.image_positions),
            image_position_masks=_pin_memory(self.image_position_masks),
            spatial_dino=spatial_dino,
        )


MultimodalPreprocessed = List[Optional[MultimodalPreprocessedItem]]


@dataclass
class MultimodalFeatureExtractorOutput:
    """Features from an interleaved text-image input batch.

    Attributes:
        global_context: Per-sample Qwen-VL hidden states for the whole
            multimodal prompt. Each tensor is shaped
            ``[tokens, hidden * mllm_num_layers]``. Entries are ``None`` for
            classifier-free-guidance dropped samples.
        image_features: Per-sample, per-image DINO features. Each tensor is
            shaped ``[tokens, hidden * dino_num_layers]``. Entries are ``None``
            for classifier-free-guidance dropped samples.
        image_feature_metadata: Per-image DINO token metadata.
        image_positions: Independent spatial condition, in the same per-image
            order. Raw patch positions exclude CLS/register tokens; a missing
            spatial condition is represented by one ``None`` per image.
        image_position_masks: Validity masks matching the raw patch positions.
        point_clouds: Always ``None`` per sample. Optional point-cloud callers
            may still use ``MultimodalPreprocessedItem.point_cloud`` as before.
        spatial_image_features: Per-image spatial DINO features in original image
            order. An unregistered image may have ``None`` instead of unused features.
    """

    global_context: List[Optional[torch.Tensor]]
    image_features: List[Optional[List[torch.Tensor]]]
    image_feature_metadata: List[Optional[List[Dict[str, Any]]]]
    image_positions: List[Optional[List[Optional[torch.Tensor]]]]
    image_position_masks: List[Optional[List[Optional[torch.Tensor]]]]
    point_clouds: List[Optional[torch.Tensor]]
    spatial_image_features: List[Optional[List[Optional[torch.Tensor]]]]
    spatial_image_feature_metadata: List[Optional[List[Dict[str, Any]]]]
