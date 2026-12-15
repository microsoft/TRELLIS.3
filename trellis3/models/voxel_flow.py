"""Multimodal encoder-decoder sparse voxel flow implementation.

The trunk is written in *plain* ``torch.Tensor`` ops (no SparseTensor pytree
wrap inside ``self.blocks``) so dynamo can trace it end-to-end without
graph-breaks at SparseTensor boundaries. The encoder/decoder voxel stacks use
FFN-only dense voxel blocks. Supporting sub-modules (LayerNorm32, RMSNorm32,
FeedForwardNet, RoPE, the 3-D patch packers, TimestepEmbedder) are defined
locally so this module is self-contained.

Forward I/O takes a :class:`sp.SparseTensor` plus per-sample multimodal
condition mappings and returns a SparseTensor. Trunk
varlen indices (``cu_seqlens`` / ``seqlen`` / ``batch_boardcast_map``) are
pulled directly from the SparseTensor spatial cache; no bincount/cumsum on the
hot path.

Trunk attention is varlen attention using the model-level ``attn_backend``;
``auto`` selects an available FlashAttention backend or falls back to SDPA. Trunk RoPE
phases are computed from ``coords[:, 1:]`` and reused for stable coordinate
layouts inside the inference cache scope.

Compared to the historical sparse trunk block this removes SparseTensor graph
breaks inside the trunk. FlashAttention custom-op boundaries may remain when a
FlashAttention backend is selected.
"""

from collections.abc import Mapping as ABCMapping, Sequence as ABCSequence
from functools import partial
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


from ..modules import sparse as sp
from ..modules.attention import normalize_backend, varlen_attention
from ..utils.mix_precision_utils import convert_module_to, manual_cast, str_to_dtype
from ..utils.grid_frame import spatial_grid_tensors


__all__ = [
    "VoxelFlowMMEncoderDecoderModel",
    "WindowCrossAttentionLayout",
    "build_window_cross_attention_layout",
]


# ---------------------------------------------------------------------------
# Strict 3-D window cross-attention layout
# ---------------------------------------------------------------------------

class WindowCrossAttentionLayout(NamedTuple):
    """Packed varlen layout for windowed cross-attention with a KV halo.

    ``q_fwd`` gathers only queries whose windows contain KV, ordered by
    ``(batch, window)``. ``q_bwd`` maps original query order back to that packed
    attention output and is ``-1`` for inactive queries, which selects an
    appended zero row. The shared output projection is applied afterwards, so
    its bias acts as a learned fallback for inactive queries. ``kv_fwd`` gathers
    KV in the corresponding query-window order and may repeat a KV token across
    neighboring query windows.
    """

    q_fwd: torch.Tensor
    q_bwd: torch.Tensor
    kv_fwd: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cu_seqlens_kv: torch.Tensor
    max_seqlen_q: int
    max_seqlen_kv: int
    pair_count_tensor: torch.Tensor
    q_block_keys: torch.Tensor
    q_block_counts: torch.Tensor
    q_block_has_kv: torch.Tensor

    @property
    def pair_count(self) -> int:
        """Return the exact attention-pair count for diagnostics."""
        return int(self.pair_count_tensor.item())


class _PendingWindowCrossAttentionLayout(NamedTuple):
    """Device-resident layout whose scalar statistics are not materialized."""

    q_fwd: torch.Tensor
    q_bwd: torch.Tensor
    kv_fwd: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cu_seqlens_kv: torch.Tensor
    max_seqlen_q: torch.Tensor
    max_seqlen_kv: torch.Tensor
    pair_count_tensor: torch.Tensor
    q_block_keys: torch.Tensor
    q_block_counts: torch.Tensor
    q_block_has_kv: torch.Tensor


def _normalize_3d_int(
    value: Union[int, Sequence[int]],
    name: str,
    *,
    positive: bool,
) -> Tuple[int, int, int]:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer or a length-3 sequence")
    if isinstance(value, int):
        result = (int(value),) * 3
    elif isinstance(value, ABCSequence) and not isinstance(value, (str, bytes)):
        if len(value) != 3 or any(isinstance(item, bool) for item in value):
            raise ValueError(f"{name} must be an integer or a length-3 sequence")
        result = tuple(int(item) for item in value)
    else:
        raise ValueError(f"{name} must be an integer or a length-3 sequence")
    if positive and any(item <= 0 for item in result):
        raise ValueError(f"{name} values must be positive, got {result}")
    return result


def _window_batch_ids(
    cu_seqlens: torch.Tensor,
    token_count: int,
) -> torch.Tensor:
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
    return torch.repeat_interleave(
        torch.arange(lengths.shape[0], device=cu_seqlens.device, dtype=torch.long),
        lengths,
        output_size=token_count,
    )


def _counts_to_cu_seqlens(counts: torch.Tensor) -> torch.Tensor:
    return torch.cat([
        torch.zeros(1, device=counts.device, dtype=torch.int32),
        torch.cumsum(counts.to(torch.int32), dim=0, dtype=torch.int32),
    ])


def _build_window_cross_attention_layout_tensors(
    q_positions: torch.Tensor,
    q_batch_ids: torch.Tensor,
    kv_positions: torch.Tensor,
    kv_batch_ids: torch.Tensor,
    *,
    window_size: Union[int, Sequence[int]],
) -> _PendingWindowCrossAttentionLayout:
    """Build a non-overlapping Q layout with a half-window KV halo.

    Every Q belongs to one window. For even window sizes, every KV belongs to
    the two overlapping half-halo windows on each axis, producing eight 3-D
    memberships. Active window tables are joined in parallel with
    ``searchsorted``; there is no per-window Python lookup. Query windows
    without KV are omitted from FlashAttention and get a zero attention result
    before the shared spatial output projection.
    """
    size_values = _normalize_3d_int(
        window_size, "window_size", positive=True,
    )
    if any(value % 2 for value in size_values):
        raise ValueError(
            "window_size values must be even for a half-window KV halo, "
            f"got {size_values}"
        )
    if len(set(size_values)) == 1:
        size: Union[int, torch.Tensor] = size_values[0]
    else:
        size = torch.tensor(
            size_values,
            device=q_positions.device,
            dtype=torch.long,
        )
    q_positions_long = q_positions.long()
    kv_positions_long = kv_positions.long()
    q_windows = torch.div(
        q_positions_long,
        size,
        rounding_mode="floor",
    )
    kv_home_windows = torch.div(
        kv_positions_long,
        size,
        rounding_mode="floor",
    )
    kv_neighbor_steps = torch.where(
        torch.remainder(kv_positions_long, size) < size // 2,
        -torch.ones_like(kv_positions_long),
        torch.ones_like(kv_positions_long),
    )
    corner_bits = (
        torch.arange(8, device=kv_positions.device)[:, None]
        .bitwise_right_shift(torch.arange(3, device=kv_positions.device)[None])
        .bitwise_and(1)
    )
    kv_windows = (
        kv_home_windows[:, None, :]
        + corner_bits[None] * kv_neighbor_steps[:, None, :]
    ).reshape(-1, 3)
    kv_candidate_indices = torch.arange(
        kv_positions.shape[0], device=kv_positions.device, dtype=torch.long,
    ).repeat_interleave(8)
    kv_candidate_batch_ids = kv_batch_ids.repeat_interleave(8)

    empty_long = torch.empty(0, device=q_positions.device, dtype=torch.long)
    empty_bool = torch.empty(0, device=q_positions.device, dtype=torch.bool)
    empty_cu = torch.zeros(1, device=q_positions.device, dtype=torch.int32)
    zero_count = torch.zeros((), device=q_positions.device, dtype=torch.long)
    if q_positions.shape[0] == 0:
        return _PendingWindowCrossAttentionLayout(
            empty_long,
            empty_long,
            empty_long,
            empty_cu,
            empty_cu,
            zero_count,
            zero_count,
            zero_count,
            empty_long,
            empty_long,
            empty_bool,
        )

    all_windows = torch.cat([q_windows, kv_windows], dim=0)
    coord_min = all_windows.amin(dim=0)
    coord_span = all_windows.amax(dim=0) - coord_min + 1

    def encode_keys(batch_ids: torch.Tensor, windows: torch.Tensor) -> torch.Tensor:
        normalized = windows - coord_min
        return (
            (
                (batch_ids * coord_span[0] + normalized[:, 0])
                * coord_span[1]
                + normalized[:, 1]
            )
            * coord_span[2]
            + normalized[:, 2]
        )

    q_token_keys = encode_keys(q_batch_ids, q_windows)
    kv_token_keys = encode_keys(kv_candidate_batch_ids, kv_windows)
    q_sort = torch.argsort(q_token_keys, stable=True)
    q_block_keys, q_block_counts = torch.unique_consecutive(
        q_token_keys[q_sort], return_counts=True,
    )

    if kv_positions.shape[0] == 0:
        q_block_has_kv = torch.zeros_like(q_block_keys, dtype=torch.bool)
        q_bwd = torch.full(
            (q_positions.shape[0],), -1, device=q_positions.device, dtype=torch.long,
        )
        return _PendingWindowCrossAttentionLayout(
            empty_long,
            q_bwd,
            empty_long,
            empty_cu,
            empty_cu,
            zero_count,
            zero_count,
            zero_count,
            q_block_keys,
            q_block_counts,
            q_block_has_kv,
        )

    kv_base_fwd = torch.argsort(kv_token_keys, stable=True)
    kv_block_keys, kv_block_counts = torch.unique_consecutive(
        kv_token_keys[kv_base_fwd], return_counts=True,
    )
    kv_slots = torch.searchsorted(kv_block_keys, q_block_keys)
    safe_slots = kv_slots.clamp_max(kv_block_keys.shape[0] - 1)
    q_block_has_kv = (
        (kv_slots < kv_block_keys.shape[0])
        & (kv_block_keys[safe_slots] == q_block_keys)
    )

    q_sorted_active = torch.repeat_interleave(
        q_block_has_kv,
        q_block_counts,
        output_size=q_positions.shape[0],
    )
    q_fwd = q_sort[q_sorted_active]
    q_bwd = torch.full(
        (q_positions.shape[0],), -1, device=q_positions.device, dtype=torch.long,
    ).scatter(
        0,
        q_fwd,
        torch.arange(q_fwd.shape[0], device=q_positions.device, dtype=torch.long),
    )
    active_q_counts = q_block_counts[q_block_has_kv]
    active_kv_slots = safe_slots[q_block_has_kv]
    active_kv_counts = kv_block_counts[active_kv_slots]

    selected_kv_blocks = torch.zeros_like(kv_block_keys, dtype=torch.bool)
    selected_kv_blocks[active_kv_slots] = True
    selected_kv_tokens = torch.repeat_interleave(
        selected_kv_blocks,
        kv_block_counts,
        output_size=kv_windows.shape[0],
    )
    kv_fwd = kv_candidate_indices[kv_base_fwd[selected_kv_tokens]]
    cu_q = _counts_to_cu_seqlens(active_q_counts)
    cu_kv = _counts_to_cu_seqlens(active_kv_counts)
    max_q_tensor = active_q_counts.max() if active_q_counts.numel() else zero_count
    max_kv_tensor = active_kv_counts.max() if active_kv_counts.numel() else zero_count
    pair_count_tensor = (active_q_counts * active_kv_counts).sum()
    return _PendingWindowCrossAttentionLayout(
        q_fwd,
        q_bwd,
        kv_fwd,
        cu_q,
        cu_kv,
        max_q_tensor,
        max_kv_tensor,
        pair_count_tensor,
        q_block_keys,
        q_block_counts,
        q_block_has_kv,
    )


def _materialize_window_cross_attention_layouts(
    layouts: Sequence[_PendingWindowCrossAttentionLayout],
) -> Tuple[WindowCrossAttentionLayout, ...]:
    """Materialize all required max lengths with at most one device sync."""
    active_layouts = [
        layout for layout in layouts if layout.q_fwd.shape[0] > 0
    ]
    max_tensors = [
        value
        for layout in active_layouts
        for value in (layout.max_seqlen_q, layout.max_seqlen_kv)
    ]
    max_values = iter(
        int(value) for value in (
            torch.stack(max_tensors).tolist() if max_tensors else ()
        )
    )
    materialized = []
    for layout in layouts:
        if layout.q_fwd.shape[0] > 0:
            max_q, max_kv = next(max_values), next(max_values)
        else:
            max_q = max_kv = 0
        materialized.append(WindowCrossAttentionLayout(
            layout.q_fwd,
            layout.q_bwd,
            layout.kv_fwd,
            layout.cu_seqlens_q,
            layout.cu_seqlens_kv,
            max_q,
            max_kv,
            layout.pair_count_tensor,
            layout.q_block_keys,
            layout.q_block_counts,
            layout.q_block_has_kv,
        ))
    return tuple(materialized)


def build_window_cross_attention_layout(
    q_positions: torch.Tensor,
    q_cu_seqlens: torch.Tensor,
    kv_positions: torch.Tensor,
    kv_cu_seqlens: torch.Tensor,
    *,
    window_size: Union[int, Sequence[int]],
) -> WindowCrossAttentionLayout:
    """Build and validate a batched Q-window/half-halo-KV layout."""
    if q_positions.dim() != 2 or q_positions.shape[-1] != 3:
        raise ValueError(f"q_positions must be [Tq,3], got {tuple(q_positions.shape)}")
    if kv_positions.dim() != 2 or kv_positions.shape[-1] != 3:
        raise ValueError(f"kv_positions must be [Tkv,3], got {tuple(kv_positions.shape)}")
    if q_cu_seqlens.dim() != 1 or kv_cu_seqlens.dim() != 1:
        raise ValueError("q_cu_seqlens and kv_cu_seqlens must be one-dimensional")
    if q_cu_seqlens.shape != kv_cu_seqlens.shape:
        raise ValueError(
            "q_cu_seqlens and kv_cu_seqlens must describe the same batch size"
        )
    if q_positions.device != kv_positions.device:
        raise ValueError("q_positions and kv_positions must be on the same device")
    if q_cu_seqlens.device != q_positions.device or kv_cu_seqlens.device != q_positions.device:
        raise ValueError("positions and cu_seqlens must be on the same device")
    if q_cu_seqlens.numel() < 2:
        raise ValueError("cu_seqlens must contain at least the initial and final offsets")
    q_start, kv_start, q_end, kv_end = torch.stack([
        q_cu_seqlens[0],
        kv_cu_seqlens[0],
        q_cu_seqlens[-1],
        kv_cu_seqlens[-1],
    ]).tolist()
    if q_start != 0 or kv_start != 0:
        raise ValueError("cu_seqlens must start at zero")
    if q_end != q_positions.shape[0]:
        raise ValueError("q_cu_seqlens final offset must equal the query token count")
    if kv_end != kv_positions.shape[0]:
        raise ValueError("kv_cu_seqlens final offset must equal the KV token count")

    pending = _build_window_cross_attention_layout_tensors(
        q_positions,
        _window_batch_ids(q_cu_seqlens, q_positions.shape[0]),
        kv_positions,
        _window_batch_ids(kv_cu_seqlens, kv_positions.shape[0]),
        window_size=window_size,
    )
    return _materialize_window_cross_attention_layouts((pending,))[0]


# ---------------------------------------------------------------------------
# Local dense building blocks
# ---------------------------------------------------------------------------

class LayerNorm32(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_dtype = x.dtype
        x = manual_cast(x, torch.float32)
        weight = manual_cast(self.weight, torch.float32) if self.weight is not None else None
        bias = manual_cast(self.bias, torch.float32) if self.bias is not None else None
        o = F.layer_norm(x, self.normalized_shape, weight, bias, self.eps)
        return manual_cast(o, x_dtype)


class RMSNorm32(nn.RMSNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_dtype = x.dtype
        x = manual_cast(x, torch.float32)
        weight = manual_cast(self.weight, torch.float32) if self.weight is not None else None
        o = F.rms_norm(x, self.normalized_shape, weight, self.eps)
        return manual_cast(o, x_dtype)


def _inference_token_chunks(module, function, inputs, chunk_size, output_devices=None):
    """Preallocate chunked pointwise outputs without splitting attention."""
    if chunk_size < 0:
        raise ValueError('Inference token chunk size must be nonnegative')
    if chunk_size == 0:
        if output_devices is not None:
            raise ValueError('Output offload requires inference token chunking')
        return function(*inputs)
    if module.training or torch.is_grad_enabled():
        raise RuntimeError('Inference token chunking requires eval and no_grad')
    count = len(inputs[0])
    if count <= chunk_size and (output_devices is None or count == 0):
        result = function(*inputs)
        if output_devices is None:
            return result
        parts = result if isinstance(result, tuple) else (result,)
        if len(output_devices) != len(parts):
            raise ValueError('One output device per chunk result is required')
        outputs = tuple(value.to(device) for value, device in zip(parts, output_devices))
        return outputs if isinstance(result, tuple) else outputs[0]
    buffers = None
    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        result = function(*(value[start:stop] for value in inputs))
        parts = result if isinstance(result, tuple) else (result,)
        if buffers is None:
            devices = output_devices if output_devices is not None else tuple(value.device for value in parts)
            if len(devices) != len(parts):
                raise ValueError('One output device per chunk result is required')
            buffers = tuple(value.new_empty((count, *value.shape[1:]), device=device)
                            for value, device in zip(parts, devices))
            tuple_result = isinstance(result, tuple)
        for output, value in zip(buffers, parts):
            output[start:stop].copy_(value)
        del result, parts, value
    return buffers if tuple_result else buffers[0]


class FeedForwardNet(nn.Module):
    TYPES = {"gelu", "swiglu"}

    @staticmethod
    def _gelu_hidden_channels(channels: int, mlp_ratio: float) -> int:
        return max(1, int(channels * mlp_ratio))

    @classmethod
    def hidden_channels_for(cls, channels: int, mlp_ratio: float, ffn_type: str = "gelu") -> int:
        ffn_type = str(ffn_type).lower()
        gelu_hidden = cls._gelu_hidden_channels(channels, mlp_ratio)
        if ffn_type == "gelu":
            return gelu_hidden
        if ffn_type == "swiglu":
            return max(1, int(round(gelu_hidden * 2.0 / 3.0)))
        raise ValueError(f"Unknown ffn_type {ffn_type!r}; expected one of {sorted(cls.TYPES)}")

    def __init__(self, channels: int, mlp_ratio: float = 4.0, ffn_type: str = "gelu"):
        super().__init__()
        self.channels = int(channels)
        self.mlp_ratio = float(mlp_ratio)
        self.ffn_type = str(ffn_type).lower()
        if self.ffn_type not in self.TYPES:
            raise ValueError(f"Unknown ffn_type {ffn_type!r}; expected one of {sorted(self.TYPES)}")

        self.hidden_channels = self.hidden_channels_for(self.channels, self.mlp_ratio, self.ffn_type)
        if self.ffn_type == "gelu":
            self.mlp = nn.Sequential(
                nn.Linear(channels, self.hidden_channels),
                nn.GELU(approximate="tanh"),
                nn.Linear(self.hidden_channels, channels),
            )
        else:
            self.gate_proj = nn.Linear(channels, self.hidden_channels)
            self.up_proj = nn.Linear(channels, self.hidden_channels)
            self._out_proj = nn.Linear(self.hidden_channels, channels)

    def forward(self, x: torch.Tensor, *, inference_chunk_size: int = 0) -> torch.Tensor:
        if inference_chunk_size:
            return _inference_token_chunks(self, self.forward, (x,), inference_chunk_size)
        if self.ffn_type == "gelu":
            return self.mlp(x)
        gate = self.gate_proj(x)
        if not self.training and not torch.is_grad_enabled():
            F.silu(gate, inplace=True)
            gate.mul_(self.up_proj(x))
            return self.out_proj(gate)
        return self.out_proj(F.silu(gate) * self.up_proj(x))

    @property
    def out_proj(self) -> nn.Linear:
        if self.ffn_type == "gelu":
            return self.mlp[2]
        return self._out_proj


class ResidualSwiGLUBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        mlp_ratio: float = 4.0,
        norm_type: str = "rms",
    ):
        super().__init__()
        norm_cls = {"layer": LayerNorm32, "rms": RMSNorm32}[norm_type]
        self.norm = norm_cls(
            channels,
            elementwise_affine=False,
            eps=1e-6,
        )
        self.mlp = FeedForwardNet(
            channels,
            mlp_ratio=mlp_ratio,
            ffn_type="swiglu",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.norm(x))


class MultiHeadRMSNorm(nn.Module):
    """Per-head RMSNorm with fp32 accumulation; in-place callers must own the input."""

    def __init__(self, head_dim: int, num_heads: int):
        super().__init__()
        self.scale = head_dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(num_heads, head_dim))

    def forward(self, x: torch.Tensor, *, inplace: bool = False) -> torch.Tensor:
        if inplace and torch.is_grad_enabled():
            raise ValueError("In-place head normalization requires no_grad")
        if not torch.is_grad_enabled() and (inplace or x.shape[0] > 4096):
            output = x if inplace else torch.empty_like(x)
            for start in range(0, x.shape[0], 4096):
                chunk = x[start:start + 4096]
                output[start:start + 4096] = (
                    F.normalize(chunk.float(), dim=-1) * self.gamma * self.scale).to(x.dtype)
            return output
        return (F.normalize(x.float(), dim=-1) * self.gamma * self.scale).to(x.dtype)


# ---------------------------------------------------------------------------
# Timestep embedder
# ---------------------------------------------------------------------------

class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep embedder with a shared stem + multiple output heads."""

    def __init__(self, hidden_size: int,
                 out_sizes: Union[int, Sequence[int]],
                 frequency_embedding_size: int = 256):
        super().__init__()
        self._single = isinstance(out_sizes, int)
        if self._single:
            out_sizes = (out_sizes,)
        self.stem = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
        )
        self.outs = nn.ModuleList([
            nn.Linear(hidden_size, out_size, bias=True) for out_size in out_sizes
        ])
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -np.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        h = self.stem(t_freq)
        outs = tuple(head(h) for head in self.outs)
        return outs[0] if self._single else outs


# ---------------------------------------------------------------------------
# Dense within-block patch packers
# ---------------------------------------------------------------------------

class PatchMerging3D(nn.Module):
    """[N, H, W, D, C_in] -> [N, H/k, W/k, D/k, C_out]."""

    def __init__(self, in_dim: int, out_dim: int, factor: int = 4):
        super().__init__()
        self.factor = factor
        self.proj = nn.Linear(in_dim * factor ** 3, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, H, W, D, C = x.shape
        k = self.factor
        assert H % k == 0 and W % k == 0 and D % k == 0, (
            f"PatchMerging3D: spatial dims {(H, W, D)} not divisible by factor {k}"
        )
        x = x.reshape(N, H // k, k, W // k, k, D // k, k, C)
        x = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()
        x = x.reshape(N, H // k, W // k, D // k, k * k * k * C)
        return self.proj(x)


class PatchExpanding3D(nn.Module):
    """[N, H, W, D, C_in] -> [N, H*k, W*k, D*k, C_out]."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        factor: int = 4,
        norm_type: Optional[str] = None,
    ):
        super().__init__()
        if norm_type not in (None, "layer", "rms"):
            raise ValueError(f"norm_type must be None, 'layer', or 'rms', got {norm_type!r}")
        self.factor = factor
        self.out_dim = out_dim
        self.norm_type = norm_type
        self.proj = nn.Linear(in_dim, out_dim * factor ** 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.norm_type is not None:
            norm = F.rms_norm if self.norm_type == "rms" else F.layer_norm
            x = norm(x, x.shape[-1:], eps=1e-6)
        N, H, W, D, C = x.shape
        k = self.factor
        x = self.proj(x)
        x = x.reshape(N, H, W, D, k, k, k, self.out_dim)
        x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous()
        x = x.reshape(N, H * k, W * k, D * k, self.out_dim)
        return x


# ---------------------------------------------------------------------------
# Voxel-level block
# ---------------------------------------------------------------------------

class ModulatedFFNBlock3D(nn.Module):
    """FFN-only block over the 4^3 super-voxel grid."""

    mod_chunks = 3

    def __init__(
        self,
        channels: int,
        mlp_ratio: float = 4.0,
        norm_type: str = "layer",
        ffn_type: str = "gelu",
    ):
        super().__init__()
        self.channels = channels
        norm_cls = {"layer": LayerNorm32, "rms": RMSNorm32}[norm_type]
        self.norm = norm_cls(channels, elementwise_affine=False, eps=1e-6)
        self.mlp = FeedForwardNet(channels, mlp_ratio=mlp_ratio, ffn_type=ffn_type)
        mod_dim = self.mod_chunks * channels
        self.modulation = nn.Parameter(torch.randn(mod_dim) / channels ** 0.5)

    def forward(
        self,
        x: torch.Tensor,
        mod: torch.Tensor,
        mod_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        m = (self.modulation + mod).type(mod.dtype)
        if mod_idx is not None:
            if mod_idx.shape != (x.shape[0],):
                raise ValueError(
                    f"mod_idx must have shape [{x.shape[0]}], got {tuple(mod_idx.shape)}"
                )
            m = m[mod_idx]
        if m.ndim == 2:
            m = m.view(m.shape[0], 1, 1, 1, m.shape[-1])
        elif m.ndim == 3:
            assert m.shape[1] == 64
            m = m.view(m.shape[0], 4, 4, 4, m.shape[-1])
        shift, scale, gate = m.chunk(3, dim=-1)

        h = self.norm(x)
        h = h * (1 + scale) + shift
        h = self.mlp(h)
        h = h * gate
        return x + h


# ---------------------------------------------------------------------------
# Shared attention implementation and trunk block
# ---------------------------------------------------------------------------


class AttentionImpl:
    """Model-specific rotary embeddings, window indexing and storage offload."""

    @staticmethod
    def apply_rope_varlen(x: torch.Tensor, phases: torch.Tensor, *, inplace: bool = False) -> torch.Tensor:
        if inplace:
            if torch.is_grad_enabled():
                raise ValueError("In-place RoPE requires no_grad and caller-owned input")
            for start in range(0, len(x), 4096):
                stop = start + 4096
                x[start:stop].copy_(AttentionImpl.apply_rope_varlen(x[start:stop], phases[start:stop]))
            return x
        _T, _H, D = x.shape
        half = D // 2
        x0, x1 = x.unflatten(-1, (half, 2)).unbind(-1)
        cos, sin = phases.to(x.dtype).unbind(-1)
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
        y0 = x0 * cos - x1 * sin
        y1 = x0 * sin + x1 * cos
        return torch.stack([y0, y1], dim=-1).flatten(-2)

    @staticmethod
    def compute_rope_phases(positions: torch.Tensor, freqs: torch.Tensor, head_dim: int) -> torch.Tensor:
        N, dim = positions.shape
        freq_dim = freqs.shape[0]
        angles = torch.outer(positions.reshape(-1), freqs)
        angles = angles.reshape(N, dim * freq_dim)
        half = head_dim // 2
        if angles.shape[-1] < half:
            angles = F.pad(angles, (0, half - angles.shape[-1]))
        cos = torch.cos(angles)
        sin = torch.sin(angles)
        return torch.stack([cos, sin], dim=-1)

    @staticmethod
    def varlen_self_attn(
        attn_backend: str,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        return AttentionImpl.varlen_cross_attn(
            attn_backend, q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
        )

    @staticmethod
    def varlen_cross_attn(
        attn_backend: str,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_kv: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_kv: int,
    ) -> torch.Tensor:
        if q.device.type == 'cpu' and cu_seqlens_q.device.type == 'cuda':
            if torch.is_grad_enabled():
                raise RuntimeError("CPU attention storage requires no_grad")
            device = cu_seqlens_q.device
            qb, kb = cu_seqlens_q.cpu().tolist(), cu_seqlens_kv.cpu().tolist()
            output = torch.zeros_like(q)
            for index in range(len(qb) - 1):
                if qb[index] == qb[index + 1] or kb[index] == kb[index + 1]:
                    continue
                keys = k[kb[index]:kb[index + 1]].to(device)
                values = v[kb[index]:kb[index + 1]].to(device)
                ck = torch.tensor([0, len(keys)], dtype=torch.int32, device=device)
                for start in range(qb[index], qb[index + 1], 4096):
                    stop = min(start + 4096, qb[index + 1])
                    queries = q[start:stop].to(device)
                    cq = torch.tensor([0, len(queries)], dtype=torch.int32, device=device)
                    part = AttentionImpl.varlen_cross_attn(
                        attn_backend, queries, keys, values, cq, ck, len(queries), len(keys))
                    output[start:stop].copy_(part)
                    del queries, part
                del keys, values
            return output
        return varlen_attention(
            q, k, v, cu_seqlens_q, max_seqlen_q,
            cu_seqlens_kv=cu_seqlens_kv, max_seqlen_kv=max_seqlen_kv, backend=attn_backend,
        )

    @staticmethod
    def windowed_varlen_cross_attn(
        attn_backend: str,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layout: WindowCrossAttentionLayout,
    ) -> torch.Tensor:
        """Run same-window attention and restore pre-output-projection Q order."""
        if q.device.type == 'cpu' and layout.cu_seqlens_q.device.type == 'cuda':
            output = torch.zeros_like(q)
            qb, kb = layout.cu_seqlens_q.cpu().tolist(), layout.cu_seqlens_kv.cpu().tolist()
            qi, ki = layout.q_fwd.cpu(), layout.kv_fwd.cpu()
            for index in range(len(qb) - 1):
                queries, keys = qi[qb[index]:qb[index + 1]], ki[kb[index]:kb[index + 1]]
                part = AttentionImpl.varlen_cross_attn(
                    attn_backend, q[queries], k[keys.to(k.device)], v[keys.to(v.device)],
                    layout.cu_seqlens_q[index:index + 2] - qb[index],
                    layout.cu_seqlens_kv[index:index + 2] - kb[index],
                    len(queries), len(keys))
                output.index_copy_(0, queries, part)
            return output
        if layout.q_fwd.shape[0] == 0:
            # Keep Q/K/V projections in the autograd graph so all-empty local
            # batches produce zero attention without missing parameter grads.
            dependency = (
                q.reshape(-1)[:0].sum()
                + k.reshape(-1)[:0].sum()
                + v.reshape(-1)[:0].sum()
            )
            return torch.zeros_like(q) + dependency
        active_out = AttentionImpl.varlen_cross_attn(
            attn_backend,
            q[layout.q_fwd],
            k[layout.kv_fwd],
            v[layout.kv_fwd],
            layout.cu_seqlens_q,
            layout.cu_seqlens_kv,
            layout.max_seqlen_q,
            layout.max_seqlen_kv,
        )
        padded_out = torch.cat([
            active_out,
            active_out.new_zeros((1, *active_out.shape[1:])),
        ], dim=0)
        return padded_out[layout.q_bwd]


def _indexed_affine(feats, shift, scale, indices):
    """Gather only a bounded modulation slice; keep GEMM inputs unchunked."""
    result = torch.empty_like(feats, dtype=torch.promote_types(feats.dtype, scale.dtype))
    for start in range(0, len(feats), 4096):
        stop = start + 4096
        index = indices[start:stop]
        result[start:stop] = feats[start:stop] * (1 + scale[index]) + shift[index]
    return result


def _indexed_gated_residual(feats, update, gate, indices):
    dtype = torch.promote_types(feats.dtype, torch.promote_types(update.dtype, gate.dtype))
    result = torch.empty_like(feats, dtype=dtype)
    for start in range(0, len(feats), 4096):
        stop = start + 4096
        result[start:stop] = feats[start:stop] + update[start:stop] * gate[indices[start:stop]]
    return result


class ModulatedVarlenCrossBlock(nn.Module):
    """adaLN MSA + MCA + MLP block over a packed varlen sequence.

    Forward I/O:
        feats              : [T, C]
        mod                : [M, 6*C]    (modulation table or token-aligned values)
        mod_idx            : optional [T] long table indices
        cu_seqlens         : [B+1] int32 (self-attn varlen indexing)
        max_seqlen         : int
        rope_phases        : [T, head_dim/2, 2] real cos/sin phases
        cond_feats         : [T_kv, Cc]
        cond_cu_seqlens    : [B+1] int32
        cond_max_seqlen    : int
        returns feats      : [T, C]
    """

    attention_impl = AttentionImpl

    def __init__(
        self,
        channels: int,
        ctx_channels: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        norm_type: str = "layer",
        attn_backend: str = 'auto',
        ffn_type: str = "gelu",
        use_gated_attention: bool = False,
        spatial_ctx_channels: Optional[int] = None,
    ):
        super().__init__()
        assert channels % num_heads == 0
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.attn_backend = attn_backend
        self.use_gated_attention = bool(use_gated_attention)
        self.has_spatial_condition = spatial_ctx_channels is not None

        norm_cls = {"layer": LayerNorm32, "rms": RMSNorm32}[norm_type]
        self.norm1 = norm_cls(channels, elementwise_affine=False, eps=1e-6)
        self.norm2 = norm_cls(channels, elementwise_affine=True, eps=1e-6)
        self.norm3 = norm_cls(channels, elementwise_affine=False, eps=1e-6)

        # Self-attn projections
        self.self_to_qkv = nn.Linear(
            channels,
            channels * 3 + (num_heads if self.use_gated_attention else 0),
            bias=True,
        )
        self.self_to_out = nn.Linear(channels, channels)
        self.self_q_rms_norm = MultiHeadRMSNorm(self.head_dim, num_heads)
        self.self_k_rms_norm = MultiHeadRMSNorm(self.head_dim, num_heads)

        # Cross-attn projections
        self.cross_to_q = nn.Linear(
            channels,
            channels + (num_heads if self.use_gated_attention else 0),
            bias=True,
        )
        self.cross_to_kv = nn.Linear(ctx_channels, channels * 2, bias=True)
        self.cross_to_out = nn.Linear(channels, channels)
        self.cross_q_rms_norm = MultiHeadRMSNorm(self.head_dim, num_heads)
        self.cross_k_rms_norm = MultiHeadRMSNorm(self.head_dim, num_heads)

        if self.has_spatial_condition:
            self.spatial_cross_to_q = nn.Linear(
                channels,
                channels + (num_heads if self.use_gated_attention else 0),
                bias=True,
            )
            self.spatial_cross_to_kv = nn.Linear(spatial_ctx_channels, channels * 2, bias=True)
            self.spatial_cross_to_out = nn.Linear(channels, channels)
            self.spatial_cross_q_rms_norm = MultiHeadRMSNorm(self.head_dim, num_heads)
            self.spatial_cross_k_rms_norm = MultiHeadRMSNorm(self.head_dim, num_heads)

        # MLP
        self.mlp = FeedForwardNet(channels, mlp_ratio=mlp_ratio, ffn_type=ffn_type)

        # adaLN
        self.modulation = nn.Parameter(torch.randn(6 * channels) / channels ** 0.5)

    def forward(
        self,
        feats: torch.Tensor,
        mod: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        rope_phases: torch.Tensor,
        cond_feats: torch.Tensor,
        cond_cu_seqlens: torch.Tensor,
        cond_max_seqlen: int,
        *,
        cross_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        spatial_cond_feats: Optional[torch.Tensor] = None,
        spatial_cond_cu_seqlens: Optional[torch.Tensor] = None,
        spatial_cond_max_seqlen: int = 0,
        spatial_cond_rope_phases: Optional[torch.Tensor] = None,
        spatial_cross_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        spatial_window_layout: Optional[WindowCrossAttentionLayout] = None,
        mod_idx: Optional[torch.Tensor] = None,
        inference_chunk_size: int = 0,
        inference_offload: bool = False,
    ) -> torch.Tensor:
        if inference_chunk_size < 0:
            raise ValueError("Trunk inference chunk size must be nonnegative")
        if inference_chunk_size and (self.training or torch.is_grad_enabled()):
            raise RuntimeError("Trunk inference chunking requires eval and no_grad")
        # -------- adaLN modulation --------
        T = feats.shape[0]
        m = (self.modulation + mod).type(mod.dtype)
        indexed = mod_idx is not None and not self.training and not torch.is_grad_enabled()
        if mod_idx is not None:
            if mod_idx.shape != (T,):
                raise ValueError(
                    f"mod_idx must have shape [{T}], got {tuple(mod_idx.shape)}"
                )
            if not indexed:
                m = m[mod_idx]
        if m.ndim != 2 or m.shape[1] != 6 * self.channels or (not indexed and m.shape[0] != T):
            raise ValueError(
                f"mod must have shape [{T},{6 * self.channels}], "
                f"got {tuple(m.shape)}"
            )
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = m.chunk(6, dim=-1)
        if inference_offload:
            if not inference_chunk_size or feats.device.type != 'cpu':
                raise ValueError("Trunk offload requires CPU features and positive chunk size")
            return self._forward_offloaded(
                feats, m, mod_idx, cu_seqlens, max_seqlen, rope_phases,
                cond_feats, cond_cu_seqlens, cond_max_seqlen, cross_kv,
                spatial_cond_feats, spatial_cond_cu_seqlens, spatial_cond_max_seqlen,
                spatial_cond_rope_phases, spatial_cross_kv, spatial_window_layout,
                inference_chunk_size)

        # -------- self-attention sub-block --------
        h = _inference_token_chunks(self, self.norm1, (feats,), inference_chunk_size)
        h = (_indexed_affine(h, shift_msa, scale_msa, mod_idx) if indexed
             else h * (1 + scale_msa) + shift_msa)
        if self.use_gated_attention:
            qkv, self_gate = self.self_to_qkv(h).split(
                [3 * self.channels, self.num_heads], dim=-1,
            )
            self_gate = self_gate.reshape(T, self.num_heads, 1)
        else:
            qkv = self.self_to_qkv(h)
        if not torch.is_grad_enabled():
            del h
        qkv = qkv.reshape(T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=1)
        q = self.self_q_rms_norm(q, inplace=bool(inference_chunk_size))
        k = self.self_k_rms_norm(k, inplace=bool(inference_chunk_size))
        # RoPE
        q = AttentionImpl.apply_rope_varlen(q, rope_phases, inplace=bool(inference_chunk_size))
        k = AttentionImpl.apply_rope_varlen(k, rope_phases, inplace=bool(inference_chunk_size))
        h_attn = self.attention_impl.varlen_self_attn(self.attn_backend, q, k, v, cu_seqlens, max_seqlen)  # [T, H, D]
        if not torch.is_grad_enabled():
            del qkv, q, k, v
        if self.use_gated_attention:
            h_attn = h_attn * torch.sigmoid(self_gate)
        if not torch.is_grad_enabled():
            if self.use_gated_attention:
                del self_gate
        h_attn = h_attn.reshape(T, self.channels)
        h_attn = self.self_to_out(h_attn)
        if indexed:
            feats = _indexed_gated_residual(feats, h_attn, gate_msa, mod_idx)
        else:
            h_attn = h_attn * gate_msa
            feats = feats + h_attn
        if not torch.is_grad_enabled():
            del h_attn

        # -------- cross-attention sub-block --------
        empty_spatial_inference = (
            self.has_spatial_condition and not torch.is_grad_enabled() and bool(inference_chunk_size)
            and spatial_cond_cu_seqlens is not None and spatial_cond_max_seqlen >= 0
            and ((spatial_window_layout is not None and spatial_window_layout.q_fwd.numel() == 0)
                 or spatial_cond_max_seqlen == 0)
        )
        h = _inference_token_chunks(self, self.norm2, (feats,), inference_chunk_size)
        if self.use_gated_attention:
            q, cross_gate = self.cross_to_q(h).split(
                [self.channels, self.num_heads], dim=-1,
            )
            cross_gate = cross_gate.reshape(T, self.num_heads, 1)
        else:
            q = self.cross_to_q(h)
        if not torch.is_grad_enabled() and (not self.has_spatial_condition or empty_spatial_inference):
            del h
        q = q.reshape(T, self.num_heads, self.head_dim)
        q = self.cross_q_rms_norm(q, inplace=bool(inference_chunk_size))
        if cross_kv is not None:
            k_only, v_only = cross_kv
        else:
            kv = self.cross_to_kv(cond_feats).reshape(
                cond_feats.shape[0], 2, self.num_heads, self.head_dim,
            )
            k_only, v_only = kv.unbind(dim=1)
            k_only = self.cross_k_rms_norm(k_only, inplace=not torch.is_grad_enabled())
        h_attn = self.attention_impl.varlen_cross_attn(
            self.attn_backend,
            q, k_only, v_only, cu_seqlens, cond_cu_seqlens, max_seqlen, cond_max_seqlen,
        )
        if not torch.is_grad_enabled():
            del k_only, v_only
            if cross_kv is None:
                del kv
        if self.use_gated_attention:
            h_attn = h_attn * torch.sigmoid(cross_gate)
        if not torch.is_grad_enabled():
            del q
            if self.use_gated_attention:
                del cross_gate
        h_attn = h_attn.reshape(T, self.channels)
        h_attn = self.cross_to_out(h_attn)
        cross_update = h_attn
        if not torch.is_grad_enabled():
            del h_attn

        if empty_spatial_inference:
            # Zero spatial attention still contributes the learned output bias.
            # Avoid allocating full-scene Q/gates/zero updates for absent conditions.
            if spatial_cross_kv is None:
                if spatial_cond_feats is None or spatial_cond_rope_phases is None:
                    raise ValueError("Spatial features and RoPE phases are required without cached spatial KV")
            if self.spatial_cross_to_out.bias is not None:
                cross_update.add_(self.spatial_cross_to_out.bias.to(cross_update.dtype))
        elif self.has_spatial_condition:
            if spatial_cond_cu_seqlens is None or spatial_cond_max_seqlen < 0:
                raise ValueError("spatial condition layout is required when spatial conditioning is enabled")
            if self.use_gated_attention:
                spatial_q, spatial_gate = self.spatial_cross_to_q(h).split(
                    [self.channels, self.num_heads], dim=-1,
                )
                spatial_gate = spatial_gate.reshape(T, self.num_heads, 1)
            else:
                spatial_q = self.spatial_cross_to_q(h)
            if not torch.is_grad_enabled():
                del h
            spatial_q = spatial_q.reshape(T, self.num_heads, self.head_dim)
            spatial_q = self.spatial_cross_q_rms_norm(spatial_q, inplace=bool(inference_chunk_size))
            spatial_q = AttentionImpl.apply_rope_varlen(
                spatial_q, rope_phases, inplace=bool(inference_chunk_size))
            if spatial_cross_kv is not None:
                spatial_k, spatial_v = spatial_cross_kv
            else:
                if spatial_cond_feats is None:
                    raise ValueError("spatial condition features are required without cached spatial KV")
                if spatial_cond_rope_phases is None:
                    raise ValueError("spatial condition RoPE phases are required without cached spatial KV")
                spatial_kv = self.spatial_cross_to_kv(spatial_cond_feats).reshape(
                    spatial_cond_feats.shape[0], 2, self.num_heads, self.head_dim,
                )
                spatial_k, spatial_v = spatial_kv.unbind(dim=1)
                spatial_k = self.spatial_cross_k_rms_norm(spatial_k, inplace=bool(inference_chunk_size))
                spatial_k = AttentionImpl.apply_rope_varlen(
                    spatial_k, spatial_cond_rope_phases, inplace=bool(inference_chunk_size))
            if spatial_window_layout is None:
                spatial_update = self.attention_impl.varlen_cross_attn(
                    self.attn_backend,
                    spatial_q,
                    spatial_k,
                    spatial_v,
                    cu_seqlens,
                    spatial_cond_cu_seqlens,
                    max_seqlen,
                    spatial_cond_max_seqlen,
                )
            else:
                spatial_update = self.attention_impl.windowed_varlen_cross_attn(
                    self.attn_backend,
                    spatial_q,
                    spatial_k,
                    spatial_v,
                    spatial_window_layout,
                )
            if not torch.is_grad_enabled():
                del spatial_q, spatial_k, spatial_v
                if spatial_cross_kv is None:
                    del spatial_kv
            if self.use_gated_attention:
                spatial_update = spatial_update * torch.sigmoid(spatial_gate)
            spatial_update = self.spatial_cross_to_out(
                spatial_update.reshape(T, self.channels)
            )
            if inference_chunk_size and cross_update.dtype == spatial_update.dtype:
                cross_update.add_(spatial_update)
            else:
                cross_update = cross_update + spatial_update
            if not torch.is_grad_enabled():
                del spatial_update
                if self.use_gated_attention:
                    del spatial_gate

        # The self-attention residual allocated this tensor; the block input remains untouched.
        if inference_chunk_size and feats.dtype == cross_update.dtype:
            feats.add_(cross_update)
        else:
            feats = feats + cross_update
        if not torch.is_grad_enabled():
            del cross_update

        # -------- MLP sub-block --------
        h = _inference_token_chunks(self, self.norm3, (feats,), inference_chunk_size)
        h = (_indexed_affine(h, shift_mlp, scale_mlp, mod_idx) if indexed
             else h * (1 + scale_mlp) + shift_mlp)
        h = self.mlp(h, inference_chunk_size=inference_chunk_size)
        if indexed:
            feats = _indexed_gated_residual(feats, h, gate_mlp, mod_idx)
        else:
            h = h * gate_mlp
            feats = feats + h

        return feats

    def _forward_offloaded(
        self, feats, modulation, mod_idx, cu, maximum, rope, cond, cond_cu, cond_max,
        cross_kv, spatial_cond, spatial_cu, spatial_max, spatial_rope, spatial_kv,
        spatial_layout, chunk_size,
    ):
        """Keep full-scene states/QKV on CPU; GPU work retains complete attention key sets."""
        device = self.modulation.device
        count = len(feats)
        rows = torch.arange(count)

        def chunks(function, inputs):
            return _inference_token_chunks(
                self, function, inputs, chunk_size, output_devices=('cpu',))

        def mods(indices):
            index = indices.to(device) if mod_idx is None else mod_idx[indices.to(mod_idx.device)]
            return modulation[index].chunk(6, dim=-1)

        def project_self(values, indices):
            shift, scale, _, _, _, _ = mods(indices)
            h = self.norm1(values.to(device)) * (1 + scale) + shift
            packed = self.self_to_qkv(h)
            q, k, _ = packed[:, :3 * self.channels].reshape(
                len(values), 3, self.num_heads, self.head_dim).unbind(1)
            self.self_q_rms_norm(q, inplace=True)
            self.self_k_rms_norm(k, inplace=True)
            phases = rope[indices.to(rope.device)]
            AttentionImpl.apply_rope_varlen(q, phases, inplace=True)
            AttentionImpl.apply_rope_varlen(k, phases, inplace=True)
            return packed

        packed = chunks(project_self, (feats, rows))
        q, k, v = packed[:, :3 * self.channels].reshape(
            count, 3, self.num_heads, self.head_dim).unbind(1)
        attended = self.attention_impl.varlen_self_attn(
            self.attn_backend, q, k, v, cu, maximum)
        gate = packed[:, 3 * self.channels:].clone() if self.use_gated_attention else None
        del packed, q, k, v

        def self_residual(values, update, indices):
            h = update.to(device)
            if gate is not None:
                h = h * torch.sigmoid(gate[indices].to(device).unsqueeze(-1))
            h = self.self_to_out(h.reshape(len(values), self.channels))
            return values.to(device) + h * mods(indices)[2]

        feats = chunks(self_residual, (feats, attended, rows))
        del attended, gate

        def cross_attention(spatial):
            projection = self.spatial_cross_to_q if spatial else self.cross_to_q
            qnorm = self.spatial_cross_q_rms_norm if spatial else self.cross_q_rms_norm
            kv_projection = self.spatial_cross_to_kv if spatial else self.cross_to_kv
            knorm = self.spatial_cross_k_rms_norm if spatial else self.cross_k_rms_norm
            features = spatial_cond if spatial else cond
            cached = spatial_kv if spatial else cross_kv
            key_rope = spatial_rope if spatial else None

            def project_query(values, indices):
                result = projection(self.norm2(values.to(device)))
                query = result[:, :self.channels].reshape(len(values), self.num_heads, self.head_dim)
                qnorm(query, inplace=True)
                if spatial:
                    AttentionImpl.apply_rope_varlen(query, rope[indices.to(rope.device)], inplace=True)
                return result

            packed_q = chunks(project_query, (feats, rows))
            query = packed_q[:, :self.channels].reshape(count, self.num_heads, self.head_dim)
            if cached is None:
                if features is None or (spatial and key_rope is None):
                    raise ValueError("Spatial features and RoPE phases are required without cached spatial KV")

                def project_keys(values, indices):
                    result = kv_projection(values.to(device)).reshape(
                        len(values), 2, self.num_heads, self.head_dim)
                    key = result[:, 0]
                    knorm(key, inplace=True)
                    if spatial:
                        AttentionImpl.apply_rope_varlen(key, key_rope[indices.to(key_rope.device)], inplace=True)
                    return result

                if len(features):
                    packed_kv = chunks(project_keys, (features, torch.arange(len(features))))
                else:
                    packed_kv = query.new_empty((0, 2, self.num_heads, self.head_dim))
                key, value = packed_kv.unbind(1)
            else:
                key, value = cached
            if spatial and spatial_layout is not None:
                update = self.attention_impl.windowed_varlen_cross_attn(
                    self.attn_backend, query, key, value, spatial_layout)
            else:
                update = self.attention_impl.varlen_cross_attn(
                    self.attn_backend, query, key, value, cu, spatial_cu if spatial else cond_cu,
                    maximum, spatial_max if spatial else cond_max)
            gates = packed_q[:, self.channels:].clone() if self.use_gated_attention else None
            del packed_q, query, key, value
            if cached is None:
                del packed_kv
            output_projection = self.spatial_cross_to_out if spatial else self.cross_to_out

            def project_output(values, indices):
                values = values.to(device)
                if gates is not None:
                    values = values * torch.sigmoid(gates[indices].to(device).unsqueeze(-1))
                return output_projection(values.reshape(len(values), self.channels))

            return chunks(project_output, (update, rows))

        cross_update = cross_attention(False)
        if self.has_spatial_condition:
            if spatial_cu is None or spatial_max < 0:
                raise ValueError("Spatial condition layout is required")
            spatial_update = cross_attention(True)
            cross_update = chunks(
                lambda a, b: a.to(device) + b.to(device), (cross_update, spatial_update))
            del spatial_update
        feats = chunks(lambda a, b: a.to(device) + b.to(device), (feats, cross_update))
        del cross_update

        def mlp_residual(values, indices):
            values = values.to(device)
            _, _, _, shift, scale, gate = mods(indices)
            update = self.mlp(self.norm3(values) * (1 + scale) + shift)
            return values + update * gate

        return chunks(mlp_residual, (feats, rows))


class MMInputProjection(nn.Module):
    """Two-layer MLP that maps raw MM features to encoder token width."""

    def __init__(self, in_channels: int, out_channels: int, hidden_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden_channels, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_channels, out_channels, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VoxelizedPointNet(nn.Module):
    """Encode unoriented points with projected residual SwiGLU voxel features.

    ``point_mlp_depth`` and ``post_pool_mlp_depth`` count residual blocks after
    the point and pooled-feature input projections, respectively.
    Unclamped voxel coordinates use int64 keys flattened with per-axis offsets
    and spans. Outputs follow lexicographic (batch, x, y, z) group order.
    """

    def __init__(
        self,
        point_channels: int,
        out_channels: int,
        fourier_bands: int = 8,
        point_mlp_depth: int = 2,
        post_pool_mlp_depth: int = 2,
        pooling_modes: Sequence[Union[int, str]] = ("max",),
        mlp_ratio: float = 4.5,
        norm_type: str = "rms",
        post_pool_mlp_ratio: Optional[float] = None,
    ):
        super().__init__()
        self.point_channels = int(point_channels)
        self.out_channels = int(out_channels)
        self.fourier_bands = int(fourier_bands)
        self.point_mlp_depth = int(point_mlp_depth)
        self.post_pool_mlp_depth = int(post_pool_mlp_depth)
        self.pooling_modes = self._normalize_pooling_modes(pooling_modes)
        self.mlp_ratio = float(mlp_ratio)
        self.post_pool_mlp_ratio = self.mlp_ratio if post_pool_mlp_ratio is None else float(post_pool_mlp_ratio)
        self.norm_type = str(norm_type)
        self.pooled_channels = self.point_channels * len(self.pooling_modes)
        if self.fourier_bands < 1:
            raise ValueError("fourier_bands must be positive")
        if self.point_mlp_depth < 0:
            raise ValueError("point_mlp_depth must be nonnegative")
        if self.post_pool_mlp_depth < 0:
            raise ValueError("post_pool_mlp_depth must be nonnegative")
        if self.mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be positive")
        if not np.isfinite(self.post_pool_mlp_ratio) or self.post_pool_mlp_ratio <= 0:
            raise ValueError("post_pool_mlp_ratio must be finite and positive")
        if self.norm_type not in ("layer", "rms"):
            raise ValueError(
                f"norm_type must be 'layer' or 'rms', got {norm_type!r}"
            )
        frequencies = torch.pi * (2.0 ** torch.arange(self.fourier_bands, dtype=torch.float32))
        self.register_buffer("fourier_frequencies", frequencies, persistent=False)
        self.attribute_channels = 9
        self.encoded_channels = self.attribute_channels * (1 + 2 * self.fourier_bands)
        self.point_mlp = self._make_mlp(
            self.encoded_channels,
            self.point_channels,
            self.point_mlp_depth,
            self.mlp_ratio,
        )
        self.post_pool_mlp = self._make_mlp(
            self.pooled_channels,
            self.out_channels,
            self.post_pool_mlp_depth,
            self.post_pool_mlp_ratio,
        )

    @staticmethod
    def _normalize_pooling_modes(
        pooling_modes: Sequence[Union[int, str]],
    ) -> Tuple[Union[int, str], ...]:
        if isinstance(pooling_modes, (str, bytes)) or not isinstance(pooling_modes, ABCSequence):
            raise ValueError("pooling_modes must be a nonempty sequence of positive integers or 'max'")
        normalized: List[Union[int, str]] = []
        for mode in pooling_modes:
            if isinstance(mode, bool):
                raise ValueError("pooling_modes must contain positive integers or 'max'")
            if isinstance(mode, int):
                if mode < 1:
                    raise ValueError("pooling_modes integer orders must be positive")
                normalized.append(int(mode))
            elif isinstance(mode, str) and mode.lower() in ("max", "inf"):
                normalized.append("max")
            else:
                raise ValueError("pooling_modes must contain positive integers or 'max'")
        if not normalized or len(set(normalized)) != len(normalized):
            raise ValueError("pooling_modes must be nonempty and contain no duplicates")
        return tuple(normalized)

    def _make_mlp(
        self,
        in_channels: int,
        out_channels: int,
        depth: int,
        mlp_ratio: float,
    ) -> nn.Module:
        return nn.Sequential(
            nn.Linear(in_channels, out_channels),
            *[
                ResidualSwiGLUBlock(
                    out_channels,
                    mlp_ratio=mlp_ratio,
                    norm_type=self.norm_type,
                )
                for _ in range(depth)
            ],
        )

    def _pool_features(
        self,
        sorted_features: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        normalized_features = F.rms_norm(
            sorted_features.float(),
            sorted_features.shape[-1:],
            eps=1e-6,
        )
        pooled_parts: List[torch.Tensor] = []
        for mode in self.pooling_modes:
            if mode == "max":
                pooled = torch.segment_reduce(
                    normalized_features, reduce="max", lengths=counts,
                )
            else:
                pooled = torch.segment_reduce(
                    normalized_features.pow(mode), reduce="mean", lengths=counts,
                )
            pooled_parts.append(pooled)
        return torch.cat(pooled_parts, dim=-1).to(sorted_features.dtype)

    @staticmethod
    def _encode_unoriented_normals(normals: torch.Tensor) -> torch.Tensor:
        normals = F.normalize(normals.float(), dim=-1)
        nx, ny, nz = normals.unbind(dim=-1)
        sqrt2 = 2.0 ** 0.5
        return torch.stack([
            nx.square(),
            ny.square(),
            nz.square(),
            sqrt2 * nx * ny,
            sqrt2 * nx * nz,
            sqrt2 * ny * nz,
        ], dim=-1)

    def _point_attributes(
        self,
        local_points: torch.Tensor,
        normals: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat([
            local_points.float(),
            self._encode_unoriented_normals(normals),
        ], dim=-1)

    def _encode_attributes(self, attributes: torch.Tensor) -> torch.Tensor:
        attributes_fp32 = attributes.float()
        angles = attributes_fp32[..., None] * self.fourier_frequencies
        encoded = torch.cat([
            attributes_fp32,
            torch.sin(angles).flatten(-2),
            torch.cos(angles).flatten(-2),
        ], dim=-1)
        return encoded.to(self.point_mlp[0].weight.dtype)

    @staticmethod
    def voxelize_positions(
        points: torch.Tensor,
        batch_ids: torch.Tensor,
        voxel_resolutions: torch.Tensor,
        grid_frames=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        point_resolutions = voxel_resolutions[batch_ids.long()]
        if grid_frames is None:
            voxel_coords = torch.floor(
                (points.float() + 0.5) * point_resolutions[:, None]
            ).long()
        else:
            origins, pitches = spatial_grid_tensors(grid_frames, voxel_resolutions, points.device)
            enabled = torch.tensor([f is not None for f in grid_frames], device=points.device)[batch_ids.long()]
            old_coords = torch.floor((points.float() + 0.5) * point_resolutions[:, None]).long()
            new_coords = torch.floor(
                (points.float() - origins[batch_ids.long()]) / pitches[batch_ids.long(), None]
            ).long()
            voxel_coords = torch.where(enabled[:, None], new_coords, old_coords)
            point_resolutions = torch.where(enabled, pitches[batch_ids.long()].reciprocal(), point_resolutions)
        return voxel_coords, point_resolutions

    def forward(
        self,
        point_cloud: torch.Tensor,
        batch_ids: torch.Tensor,
        batch_size: int,
        voxel_resolutions: torch.Tensor,
        grid_frames=None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if point_cloud.dim() != 2 or point_cloud.shape[-1] != 6:
            raise ValueError(f"point_cloud must be [N,6], got {tuple(point_cloud.shape)}")
        if batch_ids.shape != (point_cloud.shape[0],):
            raise ValueError(f"spatial batch_ids must be [N], got {tuple(batch_ids.shape)}")
        if voxel_resolutions.shape != (batch_size,):
            raise ValueError(
                f"voxel_resolutions must be [{batch_size}], got {tuple(voxel_resolutions.shape)}"
            )
        if bool((voxel_resolutions <= 0).any()):
            raise ValueError("voxel_resolutions must be positive")

        points = point_cloud[:, :3]
        normals = point_cloud[:, 3:]
        voxel_resolutions = voxel_resolutions.to(device=point_cloud.device, dtype=torch.long)
        voxel_coords, point_resolutions = self.voxelize_positions(
            points, batch_ids, voxel_resolutions, grid_frames=grid_frames,
        )

        if point_cloud.shape[0] == 0:
            empty_attributes = point_cloud.new_empty((0, self.attribute_channels))
            point_features = self.point_mlp(self._encode_attributes(empty_attributes))
            pooled_features = point_features.repeat(1, len(self.pooling_modes))
            pooled = self.post_pool_mlp(pooled_features)
            return (
                pooled,
                point_cloud.new_empty((0, 3), dtype=torch.float32),
                torch.zeros(batch_size, device=point_cloud.device, dtype=torch.int32),
            )

        coord_min = voxel_coords.amin(dim=0)
        coord_span = voxel_coords.amax(dim=0) - coord_min + 1
        normalized = voxel_coords - coord_min
        flat_keys = (
            (batch_ids.long() * coord_span[0] + normalized[:, 0])
            * coord_span[1] + normalized[:, 1]
        ) * coord_span[2] + normalized[:, 2]
        sorted_keys, order = torch.sort(flat_keys)
        _, counts = torch.unique_consecutive(
            sorted_keys, return_counts=True,
        )
        sorted_points = points[order]
        sorted_normals = normals[order]
        sorted_coords = voxel_coords[order]
        sorted_resolutions = point_resolutions[order]
        voxel_centers = (
            (sorted_coords.to(sorted_points.dtype) + 0.5)
            / sorted_resolutions[:, None].to(sorted_points.dtype)
            - 0.5
        )
        if grid_frames is not None:
            origins, pitches = spatial_grid_tensors(grid_frames, voxel_resolutions, points.device)
            new_centers = (
                origins[batch_ids.long()[order]]
                + (sorted_coords.to(sorted_points.dtype) + 0.5) * pitches[batch_ids.long()[order], None]
            )
            enabled = torch.tensor([f is not None for f in grid_frames], device=points.device)[batch_ids.long()[order]]
            voxel_centers = torch.where(enabled[:, None], new_centers, voxel_centers)
        local_points = (
            (sorted_points - voxel_centers)
            * sorted_resolutions[:, None].to(sorted_points.dtype)
        )
        point_attributes = self._point_attributes(local_points, sorted_normals)
        sorted_features = self.point_mlp(self._encode_attributes(point_attributes))
        pooled_features = self._pool_features(sorted_features, counts)
        pooled = self.post_pool_mlp(pooled_features)
        first_indices = torch.cumsum(counts, dim=0) - counts
        pooled_positions = sorted_coords[first_indices].float()
        voxel_batch_ids = batch_ids.long()[order[first_indices]]
        lengths = torch.bincount(voxel_batch_ids, minlength=batch_size).to(torch.int32)
        return pooled, pooled_positions, lengths


class VarlenConditionEncoderBlock(nn.Module):
    """Transformer encoder block over packed variable-length condition tokens."""

    attention_impl = AttentionImpl

    def __init__(
        self,
        channels: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        norm_type: str = "layer",
        attn_backend: str = "auto",
        ffn_type: str = "gelu",
        use_gated_attention: bool = False,
    ):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels={channels} must be divisible by num_heads={num_heads}")
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.attn_backend = attn_backend
        self.use_gated_attention = bool(use_gated_attention)

        norm_cls = {"layer": LayerNorm32, "rms": RMSNorm32}[norm_type]
        self.norm1 = norm_cls(channels, elementwise_affine=False, eps=1e-6)
        self.norm2 = norm_cls(channels, elementwise_affine=False, eps=1e-6)
        self.to_qkv = nn.Linear(
            channels,
            channels * 3 + (num_heads if self.use_gated_attention else 0),
            bias=True,
        )
        self.to_out = nn.Linear(channels, channels)
        self.q_rms_norm = MultiHeadRMSNorm(self.head_dim, num_heads)
        self.k_rms_norm = MultiHeadRMSNorm(self.head_dim, num_heads)
        self.mlp = FeedForwardNet(channels, mlp_ratio=mlp_ratio, ffn_type=ffn_type)

    def forward(
        self,
        feats: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        *,
        rope_phases: Optional[torch.Tensor] = None,
        window_layout: Optional[WindowCrossAttentionLayout] = None,
    ) -> torch.Tensor:
        T = feats.shape[0]
        h = self.norm1(feats)
        if self.use_gated_attention:
            qkv, gate = self.to_qkv(h).split(
                [3 * self.channels, self.num_heads], dim=-1,
            )
            gate = gate.reshape(T, self.num_heads, 1)
        else:
            qkv = self.to_qkv(h)
        qkv = qkv.reshape(T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=1)
        q = self.q_rms_norm(q)
        k = self.k_rms_norm(k)
        if rope_phases is not None:
            q = AttentionImpl.apply_rope_varlen(q, rope_phases)
            k = AttentionImpl.apply_rope_varlen(k, rope_phases)
        if window_layout is None:
            h = self.attention_impl.varlen_self_attn(self.attn_backend, q, k, v, cu_seqlens, max_seqlen)
        else:
            h = self.attention_impl.windowed_varlen_cross_attn(self.attn_backend, q, k, v, window_layout)
        if self.use_gated_attention:
            h = h * torch.sigmoid(gate)
        h = h.reshape(T, self.channels)
        feats = feats + self.to_out(h)
        feats = feats + self.mlp(self.norm2(feats))
        return feats


class VoxelFlowMMEncoderDecoderModel(nn.Module):
    """Voxel flow model with dedicated semantic and spatial condition paths.

    Conditions are per-sample mappings (or None) with mllm_context and dino_context.
    dino_metadata is a prompt-ordered list of per-image raw grid_size/prefix_tokens
    mappings, required for nonempty DINO inputs when dino_pack_size > 1.
    Spatial inputs are paired spatial_dino_context/spatial_points tensors and an
    optional point_cloud tensor. Image-grid filtering belongs to conditioning.
    """

    def __init__(
        self,
        in_channels: int,
        model_channels: int,
        out_channels: int,
        num_blocks: int,
        voxel_channels: int,
        num_voxel_blocks: int,
        mllm_cond_channels: int,
        dino_cond_channels: int,
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        mlp_ratio: float = 4,
        rope_freq: Tuple[float, float] = (1.0, 10000.0),
        dtype: str = "float32",
        norm_type: str = "layer",
        attn_backend: str = "auto",
        internal_guidance_layer: Optional[int] = None,
        mm_encoder_num_blocks: int = 2,
        mm_input_mlp_ratio: float = 1.0,
        mm_encoder_num_heads: Optional[int] = None,
        mm_encoder_mlp_ratio: Optional[float] = None,
        mm_encoder_norm_type: Optional[str] = None,
        ffn_type: str = "gelu",
        voxel_ffn_type: Optional[str] = None,
        mm_encoder_ffn_type: Optional[str] = None,
        dino_pack_size: int = 1,
        use_gated_attention: bool = False,
        use_spatial_condition: bool = False,
        spatial_window_size: Optional[Union[int, Sequence[int]]] = None,
        spatial_point_channels: int = 512,
        spatial_point_mlp_depth: int = 2,
        spatial_post_pool_mlp_depth: int = 2,
        spatial_point_mlp_ratio: float = 4.5,
        spatial_pooling_modes: Sequence[Union[int, str]] = ("max",),
        null_condition_after_encoder: bool = False,
        use_spatial_point_condition: bool = True,
        spatial_point_fourier_bands: int = 8,
        spatial_encode_point_tokens: bool = False,
        spatial_post_pool_mlp_ratio: Optional[float] = None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_blocks = num_blocks
        self.voxel_channels = voxel_channels
        self.num_voxel_blocks = num_voxel_blocks
        self.block_size = 16
        self.num_heads = num_heads or model_channels // num_head_channels
        self.mlp_ratio = mlp_ratio
        self.ffn_type = str(ffn_type).lower()
        if self.ffn_type not in FeedForwardNet.TYPES:
            raise ValueError(f"Unknown ffn_type {ffn_type!r}; expected one of {sorted(FeedForwardNet.TYPES)}")
        self.voxel_ffn_type = self.ffn_type if voxel_ffn_type is None else str(voxel_ffn_type).lower()
        if self.voxel_ffn_type not in FeedForwardNet.TYPES:
            raise ValueError(
                f"Unknown voxel_ffn_type {voxel_ffn_type!r}; expected one of {sorted(FeedForwardNet.TYPES)}"
            )
        self.mm_encoder_ffn_type = self.ffn_type if mm_encoder_ffn_type is None else str(mm_encoder_ffn_type).lower()
        if self.mm_encoder_ffn_type not in FeedForwardNet.TYPES:
            raise ValueError(
                f"Unknown mm_encoder_ffn_type {mm_encoder_ffn_type!r}; expected one of {sorted(FeedForwardNet.TYPES)}"
            )
        if norm_type not in ("layer", "rms"):
            raise ValueError(f"norm_type must be 'layer' or 'rms', got {norm_type!r}")
        self.norm_type = norm_type
        attn_backend = normalize_backend(attn_backend)
        if internal_guidance_layer is not None:
            internal_guidance_layer = int(internal_guidance_layer)
            if not (1 <= internal_guidance_layer <= num_blocks):
                raise ValueError(
                    f"internal_guidance_layer must be in [1, {num_blocks}], got {internal_guidance_layer}"
                )
        self.internal_guidance_layer = internal_guidance_layer
        self.voxel_mod_mult = 3
        self.dtype = str_to_dtype(dtype)

        trunk_head_dim = model_channels // self.num_heads
        if trunk_head_dim % 2 != 0:
            raise ValueError(
                f"model_channels // num_heads must be even for RoPE, got {trunk_head_dim}"
            )
        self.trunk_head_dim = trunk_head_dim
        self.rope_freq = rope_freq

        self.mm_encoder_num_blocks = int(mm_encoder_num_blocks)
        if self.mm_encoder_num_blocks < 1:
            raise ValueError(f"mm_encoder_num_blocks must be >= 1, got {mm_encoder_num_blocks}")
        self.mllm_cond_channels = int(mllm_cond_channels)
        self.dino_cond_channels = int(dino_cond_channels)
        self.dino_pack_size = int(dino_pack_size)
        self.use_gated_attention = bool(use_gated_attention)
        self.use_spatial_condition = bool(use_spatial_condition)
        self.use_spatial_point_condition = bool(use_spatial_point_condition)
        self.spatial_encode_point_tokens = bool(spatial_encode_point_tokens)
        self.spatial_window_size = None if spatial_window_size is None else _normalize_3d_int(
            spatial_window_size, "spatial_window_size", positive=True,
        )
        self.spatial_point_channels = int(spatial_point_channels)
        self.spatial_point_fourier_bands = int(spatial_point_fourier_bands)
        self.spatial_point_mlp_depth = int(spatial_point_mlp_depth)
        self.spatial_post_pool_mlp_depth = int(spatial_post_pool_mlp_depth)
        self.spatial_point_mlp_ratio = float(spatial_point_mlp_ratio)
        self.spatial_post_pool_mlp_ratio = (
            self.spatial_point_mlp_ratio if spatial_post_pool_mlp_ratio is None else float(spatial_post_pool_mlp_ratio)
        )
        self.spatial_pooling_modes = tuple(spatial_pooling_modes)
        self.null_condition_after_encoder = bool(null_condition_after_encoder)
        if self.dino_pack_size < 1:
            raise ValueError(f"dino_pack_size must be >= 1, got {dino_pack_size}")
        if self.use_spatial_condition and self.use_spatial_point_condition and self.spatial_point_channels < 1:
            raise ValueError("spatial_point_channels must be positive")
        self.mm_input_mlp_ratio = float(mm_input_mlp_ratio)
        self.mm_input_hidden_channels = max(1, int(round(model_channels * self.mm_input_mlp_ratio)))
        self.mm_encoder_num_heads = int(mm_encoder_num_heads if mm_encoder_num_heads is not None else self.num_heads)
        if model_channels % self.mm_encoder_num_heads != 0:
            raise ValueError(
                f"model_channels={model_channels} must be divisible by "
                f"mm_encoder_num_heads={self.mm_encoder_num_heads}"
            )
        self.mm_encoder_mlp_ratio = float(mm_encoder_mlp_ratio if mm_encoder_mlp_ratio is not None else mlp_ratio)
        self.mm_encoder_norm_type = mm_encoder_norm_type or norm_type
        if self.mm_encoder_norm_type not in ("layer", "rms"):
            raise ValueError(
                f"mm_encoder_norm_type must be 'layer' or 'rms', got {self.mm_encoder_norm_type!r}"
            )
        self.t_embedder = TimestepEmbedder(model_channels, out_sizes=(model_channels, voxel_channels))
        self.adaLN_modulation_trunk = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_channels, 6 * model_channels, bias=True),
        )
        self.adaLN_modulation_voxel = nn.Sequential(
            nn.SiLU(),
            nn.Linear(voxel_channels, self.voxel_mod_mult * voxel_channels, bias=True),
        )

        self.mm_global_proj = MMInputProjection(self.mllm_cond_channels, model_channels, self.mm_input_hidden_channels)
        self.mm_image_proj = MMInputProjection(
            self.dino_cond_channels * self.dino_pack_size * self.dino_pack_size,
            model_channels,
            self.mm_input_hidden_channels,
        )
        self.mm_encoder_blocks = nn.ModuleList([
            VarlenConditionEncoderBlock(
                model_channels,
                num_heads=self.mm_encoder_num_heads,
                mlp_ratio=self.mm_encoder_mlp_ratio,
                norm_type=self.mm_encoder_norm_type,
                attn_backend=attn_backend,
                ffn_type=self.mm_encoder_ffn_type,
                use_gated_attention=self.use_gated_attention,
            )
            for _ in range(self.mm_encoder_num_blocks)
        ])
        if self.use_spatial_condition:
            self.spatial_dino_proj = MMInputProjection(
                self.dino_cond_channels,
                model_channels,
                self.mm_input_hidden_channels,
            )
            if (model_channels // self.mm_encoder_num_heads) % 2:
                raise ValueError("Spatial encoder head dimension must be even for 3D RoPE")
            self.spatial_encoder_blocks = nn.ModuleList([
                VarlenConditionEncoderBlock(
                    model_channels,
                    num_heads=self.mm_encoder_num_heads,
                    mlp_ratio=self.mm_encoder_mlp_ratio,
                    norm_type=self.mm_encoder_norm_type,
                    attn_backend=attn_backend,
                    ffn_type=self.mm_encoder_ffn_type,
                    use_gated_attention=self.use_gated_attention,
                )
                for _ in range(self.mm_encoder_num_blocks)
            ])
            # DINO positions do not require a learned point-cloud encoder.
            if self.use_spatial_point_condition:
                self.spatial_pointnet = VoxelizedPointNet(
                    self.spatial_point_channels,
                    model_channels,
                    fourier_bands=self.spatial_point_fourier_bands,
                    point_mlp_depth=self.spatial_point_mlp_depth,
                    post_pool_mlp_depth=self.spatial_post_pool_mlp_depth,
                    pooling_modes=self.spatial_pooling_modes,
                    mlp_ratio=self.spatial_point_mlp_ratio,
                    post_pool_mlp_ratio=self.spatial_post_pool_mlp_ratio,
                    norm_type=self.norm_type,
                )
        self.input_layer = PatchMerging3D(in_channels, voxel_channels, factor=4)
        self.enc_blocks = nn.ModuleList([self._make_voxel_block() for _ in range(num_voxel_blocks)])
        self.merge_block = PatchMerging3D(voxel_channels, model_channels, factor=4)
        self.blocks = nn.ModuleList([
            ModulatedVarlenCrossBlock(
                model_channels,
                model_channels,
                num_heads=self.num_heads,
                mlp_ratio=mlp_ratio,
                norm_type=norm_type,
                attn_backend=attn_backend,
                ffn_type=self.ffn_type,
                use_gated_attention=self.use_gated_attention,
                spatial_ctx_channels=model_channels if self.use_spatial_condition else None,
            )
            for _ in range(num_blocks)
        ])

        trunk_freq_dim = trunk_head_dim // 2 // 3
        trunk_freqs = torch.arange(trunk_freq_dim, dtype=torch.float32) / trunk_freq_dim
        trunk_freqs = rope_freq[0] / (rope_freq[1] ** trunk_freqs)
        self.register_buffer("rope_freqs_trunk", trunk_freqs, persistent=False)
        if self.use_spatial_condition:
            spatial_freq_dim = model_channels // self.mm_encoder_num_heads // 2 // 3
            spatial_freqs = torch.arange(spatial_freq_dim, dtype=torch.float32) / spatial_freq_dim
            spatial_freqs = rope_freq[0] / (rope_freq[1] ** spatial_freqs)
            self.register_buffer("rope_freqs_spatial_encoder", spatial_freqs, persistent=False)

        self.c2s_proj = nn.Linear(model_channels, 64 * self.voxel_mod_mult * voxel_channels)
        self.c2s_proj_inter = nn.Linear(
            model_channels,
            64 * self.voxel_mod_mult * voxel_channels,
        ) if self.internal_guidance_layer is not None else None
        self.dec_blocks = nn.ModuleList([self._make_voxel_block() for _ in range(num_voxel_blocks)])
        self.out_layer = PatchExpanding3D(
            voxel_channels,
            out_channels,
            factor=4,
            norm_type=norm_type,
        )

        self.initialize_weights()
        self.convert_to(self.dtype)

    @staticmethod
    def _assert_mm_cond(cond: List[Optional[ABCMapping[str, Any]]]) -> List[Optional[ABCMapping[str, Any]]]:
        if not isinstance(cond, ABCSequence) or isinstance(cond, (str, bytes, ABCMapping)):
            raise ValueError("VoxelFlowMMEncoderDecoderModel cond must be a list of per-sample mappings or None")
        samples = list(cond)
        for index, sample in enumerate(samples):
            if sample is None:
                continue
            if not isinstance(sample, ABCMapping):
                raise ValueError(f"cond[{index}] must be a mapping or None, got {type(sample)}")
            missing = {"mllm_context", "dino_context"} - set(sample.keys())
            if missing:
                raise ValueError(
                    f"cond[{index}] must contain keys 'mllm_context' and 'dino_context'; missing {sorted(missing)}"
                )
            unknown = set(sample) - {
                "mllm_context", "dino_context", "dino_metadata",
                "spatial_dino_context", "spatial_points", "point_cloud",
            }
            if unknown:
                raise ValueError(f"cond[{index}] contains unsupported fields: {sorted(unknown)}")
        return samples

    def _normalize_mm_cond(
        self,
        cond: List[Optional[ABCMapping[str, Any]]],
    ) -> Tuple[List[Optional[torch.Tensor]], List[Optional[torch.Tensor]]]:
        samples = self._assert_mm_cond(cond)
        mllm_context: List[Optional[torch.Tensor]] = []
        dino_context: List[Optional[torch.Tensor]] = []
        for index, sample in enumerate(samples):
            if sample is None:
                mllm_context.append(None)
                dino_context.append(None)
                continue

            mllm = sample["mllm_context"]
            if not isinstance(mllm, torch.Tensor):
                raise ValueError(f"cond[{index}]['mllm_context'] must be a tensor, got {type(mllm)}")
            if mllm.dim() != 2:
                raise ValueError(f"cond[{index}]['mllm_context'] must be [L,C], got {tuple(mllm.shape)}")
            if mllm.shape[-1] != self.mllm_cond_channels:
                raise ValueError(
                    f"cond[{index}]['mllm_context'] has {mllm.shape[-1]} channels, but "
                    f"mllm_cond_channels={self.mllm_cond_channels}. Match it to the feature "
                    "extractor hidden size multiplied by mllm_num_layers."
                )

            dino = sample["dino_context"]
            if not isinstance(dino, torch.Tensor):
                raise ValueError(f"cond[{index}]['dino_context'] must be a tensor, got {type(dino)}")
            if dino.dim() != 2:
                raise ValueError(f"cond[{index}]['dino_context'] must be [L,C], got {tuple(dino.shape)}")
            if dino.shape[-1] != self.dino_cond_channels:
                raise ValueError(
                    f"cond[{index}]['dino_context'] has {dino.shape[-1]} channels, but "
                    f"dino_cond_channels={self.dino_cond_channels}. Match it to the feature "
                    "extractor hidden size multiplied by dino_num_layers."
                )

            mllm_context.append(mllm)
            dino_context.append(dino)
        return mllm_context, dino_context

    def _normalize_spatial_cond(
        self,
        cond: List[Optional[ABCMapping[str, Any]]],
    ) -> Tuple[List[Optional[torch.Tensor]], List[Optional[torch.Tensor]]]:
        samples = self._assert_mm_cond(cond)
        spatial_context: List[Optional[torch.Tensor]] = []
        spatial_points: List[Optional[torch.Tensor]] = []
        for index, sample in enumerate(samples):
            if sample is None:
                spatial_context.append(None)
                spatial_points.append(None)
                continue
            context = sample.get("spatial_dino_context")
            points = sample.get("spatial_points")
            if (context is None) != (points is None):
                raise ValueError(
                    f"cond[{index}] must provide both spatial_dino_context and spatial_points"
                )
            if context is None:
                spatial_context.append(None)
                spatial_points.append(None)
                continue
            if not isinstance(context, torch.Tensor) or context.dim() != 2:
                raise ValueError(
                    f"cond[{index}]['spatial_dino_context'] must be a [N,C] tensor"
                )
            if context.shape[-1] != self.dino_cond_channels:
                raise ValueError(
                    f"cond[{index}]['spatial_dino_context'] has {context.shape[-1]} channels, "
                    f"but dino_cond_channels={self.dino_cond_channels}"
                )
            if not isinstance(points, torch.Tensor) or points.shape != (context.shape[0], 3):
                raise ValueError(
                    f"cond[{index}]['spatial_points'] must be [{context.shape[0]},3]"
                )
            spatial_context.append(context)
            spatial_points.append(points)
        return spatial_context, spatial_points

    def _normalize_point_cloud_cond(
        self,
        cond: List[Optional[ABCMapping[str, Any]]],
    ) -> List[Optional[torch.Tensor]]:
        samples = self._assert_mm_cond(cond)
        point_clouds: List[Optional[torch.Tensor]] = []
        for index, sample in enumerate(samples):
            if sample is None or sample.get("point_cloud") is None:
                point_clouds.append(None)
                continue
            point_cloud = sample["point_cloud"]
            if not isinstance(point_cloud, torch.Tensor) or point_cloud.dim() != 2:
                raise ValueError(f"cond[{index}]['point_cloud'] must be a [N,6] tensor")
            if point_cloud.shape[-1] != 6:
                raise ValueError(
                    f"cond[{index}]['point_cloud'] must contain xyz+normal with 6 channels, "
                    f"got {tuple(point_cloud.shape)}"
                )
            point_clouds.append(point_cloud)
        return point_clouds

    @staticmethod
    def _validate_context(
        context: Optional[sp.SparseTensor],
        x: sp.SparseTensor,
        context_device: Optional[torch.device] = None,
    ) -> None:
        if context is None:
            return
        if not isinstance(context, sp.SparseTensor):
            raise ValueError("context must be a SparseTensor")
        device = x.device if context_device is None else context_device
        if context.device != device:
            raise ValueError(
                f"context must be on {device}, got {context.device}"
            )
        if context.shape[0] != x.shape[0]:
            raise ValueError(
                f"context batch size {context.shape[0]} does not match x batch size {x.shape[0]}"
            )
        if context.feats.shape[1:] != x.feats.shape[1:]:
            raise ValueError(
                "context features must have the same non-token shape as x: "
                f"got {tuple(context.feats.shape[1:])} and {tuple(x.feats.shape[1:])}"
            )

    def _encode_voxel_tokens(
        self,
        tensor: sp.SparseTensor,
        voxel_mod: torch.Tensor,
        mod_idx: torch.Tensor,
        inference_chunk_size: int = 0,
        inference_offload_mid: bool = False,
        inference_offload_trunk: bool = False,
        *,
        include_voxel_mid: bool = True,
    ) -> Tuple[torch.Tensor, ...]:
        def encode(feats, indices):
            token_count = feats.shape[0]
            voxel_state = feats.to(voxel_mod.device).reshape(
                token_count, self.block_size, self.block_size,
                self.block_size, self.in_channels,
            )
            voxel_state = self.input_layer(manual_cast(voxel_state, self.dtype))
            for block in self.enc_blocks:
                voxel_state = block(voxel_state, voxel_mod, mod_idx=indices)
            trunk_state = self.merge_block(voxel_state).reshape(token_count, self.model_channels)
            return (voxel_state, trunk_state) if include_voxel_mid else (trunk_state,)
        output_devices = (
            ('cpu', 'cpu' if inference_offload_trunk else voxel_mod.device)
            if inference_offload_mid else None
        )
        if output_devices is not None and not include_voxel_mid:
            output_devices = output_devices[1:]
        return self._inference_token_chunks(
            encode, (tensor.feats, mod_idx), inference_chunk_size,
            output_devices=output_devices,
        )

    def _inference_token_chunks(self, function, inputs, chunk_size, output_devices=None):
        """Bound per-token voxel temporaries, never split trunk attention.

        Opt-in only: the default returns the original full-batch computation.
        Preallocation avoids holding both a list of chunks and their concatenation.
        """
        return _inference_token_chunks(self, function, inputs, chunk_size, output_devices)

    @staticmethod
    def _build_joint_trunk_layout(
        x: sp.SparseTensor,
        x_mod_idx: torch.Tensor,
        context: sp.SparseTensor,
    ) -> Dict[str, Any]:
        coord_parts: List[torch.Tensor] = []
        mod_idx_parts: List[torch.Tensor] = []
        joint_lengths: List[int] = []
        context_mod_idx = torch.zeros(
            context.feats.shape[0],
            device=x_mod_idx.device,
            dtype=x_mod_idx.dtype,
        )
        layout_pairs = tuple(zip(x.layout, context.layout))
        device = x_mod_idx.device
        x_coords = x.coords.to(device)
        for x_layout, context_layout in zip(x.layout, context.layout):
            x_length = x_layout.stop - x_layout.start
            context_length = context_layout.stop - context_layout.start
            coord_parts.extend((x_coords[x_layout, 1:], context.coords[context_layout, 1:]))
            mod_idx_parts.extend((
                x_mod_idx[x_layout],
                context_mod_idx[context_layout],
            ))
            joint_lengths.append(x_length + context_length)

        query_indices = torch.arange(
            x.feats.shape[0], device=device, dtype=torch.long,
        ) + context.cum_seqlen[:-1][x.batch_boardcast_map.to(device)]
        cu_seqlens = (
            x.cum_seqlen.to(device=device, dtype=torch.int32)
            + context.cum_seqlen.to(torch.int32)
        )
        return {
            "layout_pairs": layout_pairs,
            "trunk_coords": torch.cat(coord_parts, dim=0),
            "trunk_mod_idx": torch.cat(mod_idx_parts, dim=0),
            "query_indices": query_indices,
            "cu_seqlens": cu_seqlens,
            "max_seqlen": max(joint_lengths),
        }

    @staticmethod
    def _pack_joint_trunk_states(
        x_state: torch.Tensor,
        context_state: torch.Tensor,
        layout_pairs: Sequence[Tuple[slice, slice]],
    ) -> torch.Tensor:
        return torch.cat([
            state
            for x_layout, context_layout in layout_pairs
            for state in (x_state[x_layout], context_state[context_layout])
        ], dim=0)

    @staticmethod
    def _tensor_cache_signature(tensor: torch.Tensor) -> Optional[Tuple[int, int, Tuple[int, ...]]]:
        if tensor.is_inference():
            return None
        return id(tensor), tensor._version, tuple(tensor.shape)

    def _get_trunk_rope_cached(
        self,
        x: sp.SparseTensor,
        trunk_coords: torch.Tensor,
        context: Optional[sp.SparseTensor] = None,
    ) -> torch.Tensor:
        scope = getattr(self, "_cache_scope", None)
        if scope is not None:
            x_coords_signature = self._tensor_cache_signature(x.coords)
            context_coords_signature = (
                None if context is None else self._tensor_cache_signature(context.coords)
            )
            if x_coords_signature is None or (
                context is not None and context_coords_signature is None
            ):
                scope = None
        if scope is not None:
            cache = scope["trunk_rope"]
            if (
                cache is not None
                and cache["x_coords_signature"] == x_coords_signature
                and cache["context_coords_signature"] == context_coords_signature
            ):
                return cache["phases"]
        phases = AttentionImpl.compute_rope_phases(
            trunk_coords.float(),
            self.rope_freqs_trunk,
            self.trunk_head_dim,
        )
        if scope is not None:
            scope["trunk_rope"] = {
                "x_coords_signature": x_coords_signature,
                "context_coords_signature": context_coords_signature,
                "phases": phases,
            }
        return phases

    def _get_joint_layout_cached(
        self,
        x: sp.SparseTensor,
        x_mod_idx: torch.Tensor,
        context: sp.SparseTensor,
    ) -> Dict[str, Any]:
        scope = getattr(self, "_cache_scope", None)
        if scope is None or x.coords.is_inference() or context.coords.is_inference():
            return self._build_joint_trunk_layout(x, x_mod_idx, context)
        cache = scope["joint_layout"]
        x_coords_signature = self._tensor_cache_signature(x.coords)
        context_coords_signature = self._tensor_cache_signature(context.coords)
        if cache is not None:
            if (
                cache["context_id"] == id(context)
                and cache["x_coords_signature"] == x_coords_signature
                and cache["context_coords_signature"] == context_coords_signature
            ):
                return cache["layout"]
        layout = self._build_joint_trunk_layout(x, x_mod_idx, context)
        if scope is not None:
            scope["joint_layout"] = {
                "context_id": id(context),
                "x_coords_signature": x_coords_signature,
                "context_coords_signature": context_coords_signature,
                "layout": layout,
            }
        return layout

    def _build_spatial_window_layouts(
        self,
        trunk_coords: torch.Tensor,
        trunk_cu_seqlens: torch.Tensor,
        spatial_positions: torch.Tensor,
        spatial_cu_seqlens: torch.Tensor,
    ) -> Tuple[WindowCrossAttentionLayout, ...]:
        if self.spatial_window_size is None:
            return ()
        trunk_coords = trunk_coords.long()
        spatial_positions = torch.floor(spatial_positions).long()
        q_batch_ids = _window_batch_ids(
            trunk_cu_seqlens, trunk_coords.shape[0],
        )
        kv_batch_ids = _window_batch_ids(
            spatial_cu_seqlens, spatial_positions.shape[0],
        )
        pending_layout = _build_window_cross_attention_layout_tensors(
            trunk_coords,
            q_batch_ids,
            spatial_positions,
            kv_batch_ids,
            window_size=self.spatial_window_size,
        )
        return _materialize_window_cross_attention_layouts(
            (pending_layout,),
        )

    def _get_spatial_window_layouts_cached(
        self,
        x: sp.SparseTensor,
        context: Optional[sp.SparseTensor],
        cond: List[Optional[ABCMapping[str, Any]]],
        trunk_coords: torch.Tensor,
        trunk_cu_seqlens: torch.Tensor,
        spatial_positions: torch.Tensor,
        spatial_cu_seqlens: torch.Tensor,
    ) -> Tuple[WindowCrossAttentionLayout, ...]:
        scope = getattr(self, "_cache_scope", None)
        if scope is None or any(tensor.is_inference() for tensor in (
            x.coords, spatial_positions, spatial_cu_seqlens,
            *((context.coords,) if context is not None else ()),
        )):
            return self._build_spatial_window_layouts(
                trunk_coords,
                trunk_cu_seqlens,
                spatial_positions,
                spatial_cu_seqlens,
            )
        key = id(cond)
        cache = scope["spatial_window"].get(key)
        x_coords_signature = self._tensor_cache_signature(x.coords)
        context_coords_signature = (
            None
            if context is None
            else self._tensor_cache_signature(context.coords)
        )
        spatial_positions_signature = self._tensor_cache_signature(spatial_positions)
        spatial_cu_signature = self._tensor_cache_signature(spatial_cu_seqlens)
        if not (
            cache is not None
            and cache["source"] is cond
            and cache["x_coords_signature"] == x_coords_signature
            and cache["context_coords_signature"] == context_coords_signature
            and cache["spatial_positions_signature"] == spatial_positions_signature
            and cache["spatial_cu_signature"] == spatial_cu_signature
        ):
            cache = {
                "source": cond,
                "x_coords_signature": x_coords_signature,
                "context_coords_signature": context_coords_signature,
                "spatial_positions_signature": spatial_positions_signature,
                "spatial_cu_signature": spatial_cu_signature,
                "layouts": self._build_spatial_window_layouts(
                    trunk_coords,
                    trunk_cu_seqlens,
                    spatial_positions,
                    spatial_cu_seqlens,
                ),
            }
            scope["spatial_window"][key] = cache
        return cache["layouts"]

    def _prepare_spatial_dino_base(
        self,
        cond: List[Optional[ABCMapping[str, Any]]],
        batch_size: int,
    ) -> Dict[str, Any]:
        spatial_context, spatial_points = self._normalize_spatial_cond(cond)
        dino_context_parts: List[torch.Tensor] = []
        dino_point_parts: List[torch.Tensor] = []
        dino_batch_parts: List[torch.Tensor] = []
        for batch_index, (context, points) in enumerate(zip(spatial_context, spatial_points)):
            if context is None or context.numel() == 0:
                continue
            context, points = context.to(self.device), points.to(self.device)
            valid = torch.isfinite(points).all(dim=-1)
            if not valid.any():
                continue
            context = context[valid]
            points = points[valid]
            dino_context_parts.append(context)
            dino_point_parts.append(points)
            dino_batch_parts.append(torch.full(
                (context.shape[0],), batch_index, device=context.device, dtype=torch.long,
            ))

        all_dino_context = torch.cat(dino_context_parts, dim=0) if dino_context_parts else torch.empty(
            (0, self.dino_cond_channels), device=self.device, dtype=self.dtype,
        )
        all_dino_points = torch.cat(dino_point_parts, dim=0) if dino_point_parts else torch.empty(
            (0, 3), device=self.device, dtype=torch.float32,
        )
        all_dino_batch_ids = torch.cat(dino_batch_parts, dim=0) if dino_batch_parts else torch.empty(
            (0,), device=self.device, dtype=torch.long,
        )
        dino_feats = self.spatial_dino_proj(manual_cast(all_dino_context, self.dtype))
        dino_lengths = torch.bincount(
            all_dino_batch_ids, minlength=batch_size,
        ).to(torch.int32)
        return {
            "features": dino_feats,
            "points": all_dino_points,
            "batch_ids": all_dino_batch_ids,
            "lengths": dino_lengths,
            "token_count": int(all_dino_context.shape[0]),
        }

    def _encode_spatial_tokens(self, features, positions, cumulative, maximum):
        windows = torch.floor(positions).long()
        layout = build_window_cross_attention_layout(
            windows, cumulative, windows, cumulative,
            window_size=self.spatial_window_size or 8,
        )
        rope = AttentionImpl.compute_rope_phases(
            positions, self.rope_freqs_spatial_encoder,
            self.model_channels // self.mm_encoder_num_heads,
        )
        for block in self.spatial_encoder_blocks:
            features = block(
                features, cumulative, maximum, rope_phases=rope, window_layout=layout,
            )
        return features, layout.pair_count_tensor

    def _prepare_spatial_cond(
        self,
        cond: List[Optional[ABCMapping[str, Any]]],
        batch_size: int,
        latent_resolution: Any,
        dino_base: Optional[ABCMapping[str, torch.Tensor]] = None,
        grid_frames=None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, Dict[str, Any]]:
        if not self.use_spatial_condition:
            raise RuntimeError("spatial condition preparation requires use_spatial_condition=True")
        voxel_resolutions = self._normalize_latent_resolutions(
            latent_resolution, batch_size, self.device,
        )
        if grid_frames is not None:
            if len(grid_frames) != batch_size:
                raise ValueError('Grid frame count must match the sample batch')
            if all(frame is None for frame in grid_frames):
                grid_frames = None
        if dino_base is None:
            dino_base = self._prepare_spatial_dino_base(cond, batch_size)
        dino_feats = dino_base["features"]
        all_dino_points = dino_base["points"]
        all_dino_batch_ids = dino_base["batch_ids"]
        dino_lengths = dino_base["lengths"]
        dino_positions = (
            (all_dino_points.float() + 0.5)
            * voxel_resolutions[all_dino_batch_ids, None]
        )
        if grid_frames is not None:
            origins, pitches = spatial_grid_tensors(grid_frames, voxel_resolutions, self.device)
            # Keep continuous DINO positions in the trunk's grid coordinate frame.
            new_positions = (
                (all_dino_points.float() - origins[all_dino_batch_ids])
                / pitches[all_dino_batch_ids, None]
            )
            enabled = torch.tensor([f is not None for f in grid_frames], device=self.device)
            dino_positions = torch.where(enabled[all_dino_batch_ids, None], new_positions, dino_positions)
        if not getattr(self, "spatial_encode_point_tokens", False):
            dino_cu = torch.cat([dino_lengths.new_zeros(1), dino_lengths.cumsum(0)]).int()
            dino_feats, encoder_pairs = self._encode_spatial_tokens(
                dino_feats, dino_positions, dino_cu, int(dino_lengths.max().item()),
            )

        raw_point_cloud_points = 0
        if getattr(self, "spatial_pointnet", None) is not None:
            point_clouds = self._normalize_point_cloud_cond(cond)
            point_cloud_parts: List[torch.Tensor] = []
            point_cloud_batch_parts: List[torch.Tensor] = []
            for batch_index, point_cloud in enumerate(point_clouds):
                if point_cloud is None or point_cloud.numel() == 0:
                    continue
                point_cloud = point_cloud.to(self.device)
                valid = torch.isfinite(point_cloud).all(dim=-1)
                if not valid.any():
                    continue
                point_cloud = point_cloud[valid]
                point_cloud_parts.append(point_cloud)
                point_cloud_batch_parts.append(torch.full(
                    (point_cloud.shape[0],),
                    batch_index,
                    device=point_cloud.device,
                    dtype=torch.long,
                ))
            all_point_cloud = (
                torch.cat(point_cloud_parts, dim=0).float()
                if point_cloud_parts else torch.empty(
                    (0, 6), device=self.device, dtype=torch.float32,
                )
            )
            all_point_cloud_batch_ids = (
                torch.cat(point_cloud_batch_parts, dim=0)
                if point_cloud_batch_parts else torch.empty(
                    (0,), device=self.device, dtype=torch.long,
                )
            )
            point_cloud_feats, point_cloud_positions, point_cloud_lengths = self.spatial_pointnet(
                all_point_cloud,
                all_point_cloud_batch_ids,
                batch_size,
                voxel_resolutions,
                **({'grid_frames': grid_frames} if grid_frames is not None else {}),
            )
            raw_point_cloud_points = int(all_point_cloud.shape[0])
        else:
            # Do not even normalize point_cloud inputs in the DINO-only path.
            point_cloud_feats = dino_feats.new_empty((0, self.model_channels))
            point_cloud_positions = dino_positions.new_empty((0, 3))
            point_cloud_lengths = torch.zeros_like(dino_lengths)
        spatial_dependency = (dino_feats.sum() + point_cloud_feats.sum()) * 0

        dino_length_list = [int(value) for value in dino_lengths.tolist()]
        point_cloud_length_list = [int(value) for value in point_cloud_lengths.tolist()]
        dino_feature_splits = dino_feats.split(dino_length_list)
        dino_position_splits = dino_positions.split(dino_length_list)
        point_cloud_feature_splits = point_cloud_feats.split(point_cloud_length_list)
        point_cloud_position_splits = point_cloud_positions.split(point_cloud_length_list)
        packed_parts: List[torch.Tensor] = []
        packed_position_parts: List[torch.Tensor] = []
        packed_lengths: List[int] = []
        for dino_feature_part, dino_position_part, point_feature_part, point_position_part in zip(
            dino_feature_splits,
            dino_position_splits,
            point_cloud_feature_splits,
            point_cloud_position_splits,
        ):
            feature_part = torch.cat([dino_feature_part, point_feature_part], dim=0)
            position_part = torch.cat([dino_position_part, point_position_part], dim=0)
            packed_parts.append(feature_part)
            packed_position_parts.append(position_part)
            packed_lengths.append(feature_part.shape[0])
        spatial_feats = torch.cat(packed_parts, dim=0) + spatial_dependency
        spatial_positions = torch.cat(packed_position_parts, dim=0)
        lengths = torch.tensor(packed_lengths, device=spatial_feats.device, dtype=torch.int32)
        spatial_cu = torch.empty(batch_size + 1, device=spatial_feats.device, dtype=torch.int32)
        spatial_cu[0] = 0
        spatial_cu[1:] = torch.cumsum(lengths, dim=0, dtype=torch.int32)
        if getattr(self, "spatial_encode_point_tokens", False):
            spatial_feats, encoder_pairs = self._encode_spatial_tokens(
                spatial_feats, spatial_positions, spatial_cu, max(packed_lengths),
            )
        if self.norm_type == "rms":
            spatial_feats = F.rms_norm(spatial_feats, spatial_feats.shape[-1:], eps=1e-6)
        else:
            spatial_feats = F.layer_norm(spatial_feats, spatial_feats.shape[-1:], eps=1e-6)
        flops_calc_params = {
            "spatial_per": [int(length) for length in packed_lengths],
            "spatial_dino_tokens": int(dino_base["token_count"]),
            "spatial_encoder_pairs": encoder_pairs,
            "raw_point_cloud_points": raw_point_cloud_points,
            "point_cloud_voxels": int(point_cloud_feats.shape[0]),
        }
        return spatial_feats, spatial_positions, spatial_cu, max(packed_lengths), flops_calc_params

    @staticmethod
    def _normalize_latent_resolutions(
        latent_resolution: Any,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if latent_resolution is None:
            raise ValueError(
                "latent_resolution is required when spatial conditioning is enabled"
            )
        resolutions = torch.as_tensor(
            latent_resolution, device=device, dtype=torch.long,
        ).reshape(-1)
        if resolutions.numel() == 1:
            resolutions = resolutions.expand(batch_size)
        if resolutions.shape != (batch_size,) or bool((resolutions <= 0).any()):
            raise ValueError(
                f"latent_resolution must contain {batch_size} positive values, "
                f"got {resolutions.tolist()}"
            )
        return resolutions

    @staticmethod
    def _pack_dino_tensor(
        tensor: torch.Tensor,
        pack_size: int,
        metadata: ABCMapping[str, Any],
    ) -> torch.Tensor:
        if pack_size <= 1:
            return tensor
        grid_h, grid_w = metadata["grid_size"]
        prefix_len = metadata.get("prefix_tokens", 0)
        if grid_h % pack_size or grid_w % pack_size:
            raise ValueError(f"DINO grid_size must be divisible by dino_pack_size={pack_size}")
        channels = tensor.shape[-1]
        prefix = tensor[:prefix_len]
        patches = tensor[prefix_len:].reshape(
            grid_h // pack_size, pack_size, grid_w // pack_size, pack_size, channels,
        )
        patches = patches.permute(0, 2, 1, 3, 4).reshape(-1, pack_size * pack_size * channels)
        return torch.cat([prefix.repeat(1, pack_size * pack_size), patches], dim=0) if prefix_len else patches

    def _pack_dino_context(
        self,
        dino_context: List[Optional[torch.Tensor]],
        cond: Sequence[Optional[ABCMapping[str, Any]]],
    ) -> List[Optional[torch.Tensor]]:
        """Pack each image independently using explicit, prompt-ordered metadata."""
        result = []
        for index, (tensor, sample) in enumerate(zip(dino_context, cond)):
            if tensor is None:
                result.append(None)
                continue
            metadata = sample.get("dino_metadata")
            if metadata is None:
                if self.dino_pack_size > 1 and tensor.shape[0]:
                    raise ValueError("dino_pack_size > 1 requires per-image dino_metadata")
                result.append(tensor)
                continue
            if not isinstance(metadata, (list, tuple)):
                raise ValueError(f"cond[{index}]['dino_metadata'] must be a per-image list")
            parts, offset = [], 0
            for meta in metadata:
                if not isinstance(meta, ABCMapping):
                    raise ValueError("Each dino_metadata entry must be a mapping")
                grid = meta.get("grid_size")
                prefix = meta.get("prefix_tokens", 0)
                if (
                    not isinstance(grid, (list, tuple)) or len(grid) != 2
                    or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in grid)
                    or isinstance(prefix, bool) or not isinstance(prefix, int) or prefix < 0
                    or meta.get("pack_size", 1) != 1
                ):
                    raise ValueError("dino_metadata requires a positive raw grid_size and nonnegative prefix_tokens")
                length = prefix + grid[0] * grid[1]
                if offset + length > tensor.shape[0]:
                    raise ValueError("dino_metadata token count exceeds dino_context")
                parts.append(self._pack_dino_tensor(tensor[offset:offset + length], self.dino_pack_size, meta))
                offset += length
            if offset != tensor.shape[0]:
                raise ValueError("dino_metadata token count does not match dino_context")
            result.append(
                tensor if self.dino_pack_size == 1 else torch.cat(parts) if parts else
                tensor.new_empty((0, tensor.shape[-1] * self.dino_pack_size ** 2))
            )
        return result

    def _prepare_semantic_cond(
        self,
        cond: List[Optional[ABCMapping[str, Any]]],
    ) -> Tuple[torch.Tensor, torch.Tensor, int, Dict[str, Any]]:
        mllm_context, dino_context = self._normalize_mm_cond(cond)
        dino_context = self._pack_dino_context(dino_context, cond)

        mllm_pieces: List[torch.Tensor] = []
        mllm_lengths: List[int] = []
        for tensor in mllm_context:
            if tensor is not None and tensor.numel() > 0:
                mllm_pieces.append(tensor.to(self.device))
                mllm_lengths.append(tensor.shape[0])
            else:
                mllm_lengths.append(0)

        dino_pieces: List[torch.Tensor] = []
        dino_lengths: List[int] = []
        for tensor in dino_context:
            if tensor is not None and tensor.numel() > 0:
                dino_pieces.append(tensor.to(self.device))
                dino_lengths.append(tensor.shape[0])
            else:
                dino_lengths.append(0)

        # Execute both sharded projections on every rank even when a local
        # batch does not contain one modality, preserving FSDP collective order.
        all_mllm = torch.cat(mllm_pieces, dim=0) if mllm_pieces else torch.empty(
            (0, self.mllm_cond_channels), device=self.device, dtype=self.dtype,
        )
        all_mllm_proj = self.mm_global_proj(manual_cast(all_mllm, self.dtype))
        mllm_splits = (
            all_mllm_proj.split([length for length in mllm_lengths if length > 0])
            if mllm_pieces else ()
        )

        all_dino = torch.cat(dino_pieces, dim=0) if dino_pieces else torch.empty(
            (0, self.dino_cond_channels * self.dino_pack_size * self.dino_pack_size),
            device=self.device,
            dtype=self.dtype,
        )
        all_dino_proj = self.mm_image_proj(manual_cast(all_dino, self.dtype))
        dino_splits = (
            all_dino_proj.split([length for length in dino_lengths if length > 0])
            if dino_pieces else ()
        )
        projection_dependency = (all_mllm_proj.sum() + all_dino_proj.sum()) * 0

        mllm_iter = iter(mllm_splits)
        dino_iter = iter(dino_splits)
        sample_parts: List[Optional[torch.Tensor]] = []
        sample_lengths: List[int] = []
        for mllm_length, dino_length in zip(mllm_lengths, dino_lengths):
            parts: List[torch.Tensor] = []
            if mllm_length > 0:
                parts.append(next(mllm_iter))
            if dino_length > 0:
                parts.append(next(dino_iter))
            sample_parts.append(
                None if not parts else torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
            )
            sample_lengths.append(mllm_length + dino_length)

        if self.null_condition_after_encoder:
            encoder_parts = [part for part in sample_parts if part is not None]
            encoder_lengths = [length for length in sample_lengths if length > 0]
            if encoder_parts:
                encoder_feats = torch.cat(encoder_parts, dim=0) + projection_dependency
            else:
                encoder_feats = torch.zeros(
                    (1, self.model_channels), device=self.device, dtype=self.dtype,
                ) + projection_dependency
                encoder_lengths = [1]
        else:
            encoder_parts = [
                torch.zeros((1, self.model_channels), device=self.device, dtype=self.dtype)
                if part is None else part
                for part in sample_parts
            ]
            encoder_lengths = [max(length, 1) for length in sample_lengths]
            encoder_feats = torch.cat(encoder_parts, dim=0) + projection_dependency

        encoder_lengths_tensor = torch.tensor(
            encoder_lengths, device=encoder_feats.device, dtype=torch.int32,
        )
        encoder_cu = torch.empty(
            len(encoder_lengths) + 1, device=encoder_feats.device, dtype=torch.int32,
        )
        encoder_cu[0] = 0
        encoder_cu[1:] = torch.cumsum(encoder_lengths_tensor, dim=0, dtype=torch.int32)
        encoder_max = int(encoder_lengths_tensor.max().item())
        for block in self.mm_encoder_blocks:
            encoder_feats = block(encoder_feats, encoder_cu, encoder_max)
        if self.mm_encoder_norm_type == "rms":
            encoder_feats = F.rms_norm(encoder_feats, encoder_feats.shape[-1:], eps=1e-6)
        else:
            encoder_feats = F.layer_norm(encoder_feats, encoder_feats.shape[-1:], eps=1e-6)

        if self.null_condition_after_encoder:
            encoder_dependency = encoder_feats.sum() * 0
            encoded_splits = (
                encoder_feats.split([length for length in sample_lengths if length > 0])
                if any(length > 0 for length in sample_lengths) else ()
            )
            encoded_iter = iter(encoded_splits)
            final_parts = [
                torch.zeros((1, self.model_channels), device=self.device, dtype=self.dtype)
                if length == 0 else next(encoded_iter)
                for length in sample_lengths
            ]
            final_lengths = [max(length, 1) for length in sample_lengths]
            cond_feats = torch.cat(final_parts, dim=0) + encoder_dependency
        else:
            final_lengths = encoder_lengths
            cond_feats = encoder_feats

        cond_lengths = torch.tensor(
            final_lengths, device=cond_feats.device, dtype=torch.int32,
        )
        cond_cu = torch.empty(
            len(final_lengths) + 1, device=cond_feats.device, dtype=torch.int32,
        )
        cond_cu[0] = 0
        cond_cu[1:] = torch.cumsum(cond_lengths, dim=0, dtype=torch.int32)
        flops_calc_params = {
            "m_per": [int(length) for length in final_lengths],
            "mm_encoder_per": [int(length) for length in encoder_lengths],
            "mllm_tokens": int(sum(mllm_lengths)),
            "dino_tokens": int(sum(dino_lengths)),
        }
        return cond_feats, cond_cu, int(cond_lengths.max().item()), flops_calc_params

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def convert_to(self, dtype: torch.dtype) -> None:
        self.dtype = dtype
        self.mm_global_proj.apply(partial(convert_module_to, dtype=dtype))
        self.mm_image_proj.apply(partial(convert_module_to, dtype=dtype))
        self.mm_encoder_blocks.apply(partial(convert_module_to, dtype=dtype))
        if self.use_spatial_condition:
            self.spatial_dino_proj.apply(partial(convert_module_to, dtype=dtype))
            self.spatial_encoder_blocks.apply(partial(convert_module_to, dtype=dtype))
            if getattr(self, "spatial_pointnet", None) is not None:
                self.spatial_pointnet.apply(partial(convert_module_to, dtype=dtype))
        self.input_layer.apply(partial(convert_module_to, dtype=dtype))
        self.enc_blocks.apply(partial(convert_module_to, dtype=dtype))
        self.merge_block.apply(partial(convert_module_to, dtype=dtype))
        self.blocks.apply(partial(convert_module_to, dtype=dtype))
        self.c2s_proj.apply(partial(convert_module_to, dtype=dtype))
        if self.c2s_proj_inter is not None:
            self.c2s_proj_inter.apply(partial(convert_module_to, dtype=dtype))
        self.dec_blocks.apply(partial(convert_module_to, dtype=dtype))
        self.out_layer.apply(partial(convert_module_to, dtype=dtype))

    def _make_voxel_block(self) -> nn.Module:
        return ModulatedFFNBlock3D(
            self.voxel_channels,
            mlp_ratio=4,
            norm_type=self.norm_type,
            ffn_type=self.voxel_ffn_type,
        )

    def initialize_weights(self) -> None:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=np.sqrt(2.0 / (5.0 * self.model_channels)))
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        def _scaled_init(module):
            if isinstance(module, nn.Linear):
                nn.init.normal_(
                    module.weight,
                    std=1.0 / np.sqrt(5 * self.num_blocks * self.model_channels),
                )
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        for block in self.blocks:
            block.self_to_out.apply(_scaled_init)
            block.cross_to_out.apply(_scaled_init)
            if block.has_spatial_condition:
                block.spatial_cross_to_out.apply(_scaled_init)
            block.mlp.out_proj.apply(_scaled_init)

        mm_depth = max(self.mm_encoder_num_blocks, 1)
        def _scaled_init_mm(module):
            if isinstance(module, nn.Linear):
                nn.init.normal_(
                    module.weight,
                    std=1.0 / np.sqrt(5 * mm_depth * self.model_channels),
                )
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        for block in list(self.mm_encoder_blocks) + list(getattr(self, "spatial_encoder_blocks", ())):
            block.to_out.apply(_scaled_init_mm)
            block.mlp.out_proj.apply(_scaled_init_mm)

        voxel_depth = 2 * max(self.num_voxel_blocks, 1)
        std_voxel = 1.0 / np.sqrt(5 * voxel_depth * self.voxel_channels)
        def _scaled_init_voxel(module):
            if isinstance(module, (nn.Linear, nn.Conv3d)):
                nn.init.normal_(module.weight, std=std_voxel)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        for block in list(self.enc_blocks) + list(self.dec_blocks):
            block.mlp.out_proj.apply(_scaled_init_voxel)

        if self.use_spatial_condition and getattr(self, "spatial_pointnet", None) is not None:
            pointnet_stages = (
                (
                    self.spatial_pointnet.point_mlp,
                    self.spatial_point_mlp_depth,
                    self.spatial_point_channels,
                ),
                (
                    self.spatial_pointnet.post_pool_mlp,
                    self.spatial_post_pool_mlp_depth,
                    self.model_channels,
                ),
            )
            for stage, depth, channels in pointnet_stages:
                if depth == 0:
                    continue
                std = 1.0 / np.sqrt(5 * depth * channels)
                for block in list(stage)[1:]:
                    nn.init.normal_(block.mlp.out_proj.weight, std=std)
                    if block.mlp.out_proj.bias is not None:
                        nn.init.zeros_(block.mlp.out_proj.bias)

        nn.init.normal_(
            self.input_layer.proj.weight,
            std=1.0 / np.sqrt(self.in_channels * self.input_layer.factor ** 3),
        )
        nn.init.zeros_(self.input_layer.proj.bias)
        nn.init.normal_(
            self.merge_block.proj.weight,
            std=1.0 / np.sqrt(self.voxel_channels * self.merge_block.factor ** 3),
        )
        nn.init.zeros_(self.merge_block.proj.bias)
        nn.init.normal_(self.t_embedder.stem[0].weight, std=0.02)
        for head in self.t_embedder.outs:
            nn.init.normal_(head.weight, std=0.02)
        nn.init.constant_(self.adaLN_modulation_trunk[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation_trunk[-1].bias, 0)
        nn.init.constant_(self.adaLN_modulation_voxel[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation_voxel[-1].bias, 0)
        nn.init.constant_(self.out_layer.proj.weight, 0)
        nn.init.constant_(self.out_layer.proj.bias, 0)

    def _project_semantic_kv(
        self,
        cond_feats: torch.Tensor,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        cross_kv_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for block in self.blocks:
            kv = block.cross_to_kv(cond_feats).reshape(
                cond_feats.shape[0], 2, self.num_heads, self.trunk_head_dim,
            )
            key, value = kv.unbind(dim=1)
            key = block.cross_k_rms_norm(key)
            cross_kv_cache.append((key.contiguous(), value.contiguous()))
        return cross_kv_cache

    def _project_spatial_kv(
        self,
        spatial_feats: torch.Tensor,
        spatial_cond_rope_phases: torch.Tensor,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        spatial_cross_kv_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for block in self.blocks:
            spatial_kv = block.spatial_cross_to_kv(spatial_feats).reshape(
                spatial_feats.shape[0], 2, self.num_heads, self.trunk_head_dim,
            )
            spatial_key, spatial_value = spatial_kv.unbind(dim=1)
            spatial_key = block.spatial_cross_k_rms_norm(spatial_key)
            spatial_key = AttentionImpl.apply_rope_varlen(
                spatial_key, spatial_cond_rope_phases,
            )
            spatial_cross_kv_cache.append((
                spatial_key.contiguous(), spatial_value.contiguous(),
            ))
        return spatial_cross_kv_cache

    @torch.no_grad()
    def _build_semantic_cache(
        self,
        cond: List[Optional[ABCMapping[str, Any]]],
    ) -> Dict[str, Any]:
        batch_size = self._cache_scope["semantic_batch_size"]
        if batch_size and len(cond) > batch_size:
            # Semantic encoder attention is independent for each condition sample.
            chunks = [self._prepare_semantic_cond(cond[start:start + batch_size])
                      for start in range(0, len(cond), batch_size)]
            cond_feats = torch.cat([chunk[0] for chunk in chunks])
            lengths = torch.cat([chunk[1][1:] - chunk[1][:-1] for chunk in chunks])
            cond_cu = torch.cat([lengths.new_zeros(1), lengths.cumsum(0, dtype=torch.int32)])
            cond_max = max(chunk[2] for chunk in chunks)
            flops_calc_params = {
                "m_per": [value for chunk in chunks for value in chunk[3]["m_per"]],
                "mm_encoder_per": [value for chunk in chunks for value in chunk[3]["mm_encoder_per"]],
                "mllm_tokens": sum(chunk[3]["mllm_tokens"] for chunk in chunks),
                "dino_tokens": sum(chunk[3]["dino_tokens"] for chunk in chunks),
            }
            del chunks
        else:
            cond_feats, cond_cu, cond_max, flops_calc_params = self._prepare_semantic_cond(cond)
        project = self._cache_scope["cache_cross_kv"]
        return {
            "source": cond,
            "cond_feats": None if project else cond_feats,
            "cross_kv": self._project_semantic_kv(cond_feats) if project else None,
            "cond_cu": cond_cu,
            "cond_max": cond_max,
            "flops_calc_params": flops_calc_params,
        }

    def _get_semantic_cached(
        self,
        cond: List[Optional[ABCMapping[str, Any]]],
    ) -> Dict[str, Any]:
        scope = getattr(self, "_cache_scope", None)
        if scope is None:
            cond_feats, cond_cu, cond_max, flops_calc_params = (
                self._prepare_semantic_cond(cond)
            )
            return {
                "cond_feats": cond_feats,
                "cross_kv": None,
                "cond_cu": cond_cu,
                "cond_max": cond_max,
                "flops_calc_params": flops_calc_params,
            }
        key = id(cond)
        entry = scope["semantic"].get(key)
        signature = self._condition_input_cache_signature([
            None if sample is None else tuple(sample.get(name) for name in (
                "mllm_context", "dino_context", "dino_metadata",
            ))
            for sample in cond
        ])
        if signature is None:
            return self._build_semantic_cache(cond)
        if entry is None or entry["source"] is not cond or entry["signature"] != signature:
            entry = self._build_semantic_cache(cond)
            entry["signature"] = signature
            scope["semantic"][key] = entry
        return entry

    @classmethod
    def _condition_input_cache_signature(cls, value: Any) -> Any:
        """Return None when mutable inference tensors prevent safe cache reuse."""
        if isinstance(value, torch.Tensor):
            return cls._tensor_cache_signature(value)
        if isinstance(value, ABCMapping):
            items = tuple((key, cls._condition_input_cache_signature(item)) for key, item in value.items())
            return None if any(item is None for _, item in items) else items
        if isinstance(value, (list, tuple)):
            items = tuple(cls._condition_input_cache_signature(item) for item in value)
            return None if any(item is None for item in items) else items
        return (value,)

    @torch.no_grad()
    def _build_spatial_dino_cache(
        self,
        cond: List[Optional[ABCMapping[str, Any]]],
        batch_size: int,
    ) -> Dict[str, Any]:
        return {
            "source": cond,
            "value": self._prepare_spatial_dino_base(cond, batch_size),
        }

    def _get_spatial_dino_cached(
        self,
        cond: List[Optional[ABCMapping[str, Any]]],
        batch_size: int,
    ) -> Dict[str, Any]:
        scope = getattr(self, "_cache_scope", None)
        if scope is None:
            return self._prepare_spatial_dino_base(cond, batch_size)
        key = id(cond)
        entry = scope["spatial_dino"].get(key)
        input_signature = self._condition_input_cache_signature([
            None if sample is None else (
                sample.get("spatial_dino_context"), sample.get("spatial_points")
            )
            for sample in cond
        ])
        if input_signature is None:
            return self._prepare_spatial_dino_base(cond, batch_size)
        signature = (batch_size, input_signature)
        if entry is None or entry["source"] is not cond or entry["signature"] != signature:
            entry = self._build_spatial_dino_cache(cond, batch_size)
            entry["signature"] = signature
            scope["spatial_dino"][key] = entry
        return entry["value"]

    @torch.no_grad()
    def _build_spatial_cache(
        self,
        cond: List[Optional[ABCMapping[str, Any]]],
        batch_size: int,
        voxel_resolutions: torch.Tensor,
        dino_base: ABCMapping[str, torch.Tensor],
        grid_frames=None,
    ) -> Dict[str, Any]:
        spatial_feats, spatial_positions, spatial_cu, spatial_max, flops_calc_params = (
            self._prepare_spatial_cond(
                cond,
                batch_size,
                voxel_resolutions,
                dino_base=dino_base,
                **({'grid_frames': grid_frames} if grid_frames is not None else {}),
            )
        )
        spatial_rope = AttentionImpl.compute_rope_phases(
            spatial_positions,
            self.rope_freqs_trunk,
            self.trunk_head_dim,
        )
        project = self._cache_scope["cache_cross_kv"]
        return {
            "source": cond,
            "spatial_feats": None if project else spatial_feats,
            "spatial_positions": spatial_positions,
            "spatial_cross_kv": self._project_spatial_kv(
                spatial_feats, spatial_rope,
            ) if project else None,
            "spatial_cu": spatial_cu,
            "spatial_max": spatial_max,
            "spatial_rope": None if project else spatial_rope,
            "flops_calc_params": flops_calc_params,
        }

    def _get_spatial_cached(
        self,
        cond: List[Optional[ABCMapping[str, Any]]],
        batch_size: int,
        latent_resolution: Any,
        dino_base: ABCMapping[str, torch.Tensor],
        grid_frames=None,
    ) -> Dict[str, Any]:
        voxel_resolutions = self._normalize_latent_resolutions(
            latent_resolution, batch_size, self.device,
        )
        scope = getattr(self, "_cache_scope", None)
        if scope is None:
            spatial_feats, spatial_positions, spatial_cu, spatial_max, flops_calc_params = (
                self._prepare_spatial_cond(
                    cond,
                    batch_size,
                    voxel_resolutions,
                    dino_base=dino_base,
                    **({'grid_frames': grid_frames} if grid_frames is not None else {}),
                )
            )
            return {
                "spatial_feats": spatial_feats,
                "spatial_positions": spatial_positions,
                "spatial_cross_kv": None,
                "spatial_cu": spatial_cu,
                "spatial_max": spatial_max,
                "spatial_rope": AttentionImpl.compute_rope_phases(
                    spatial_positions,
                    self.rope_freqs_trunk,
                    self.trunk_head_dim,
                ),
                "flops_calc_params": flops_calc_params,
            }
        resolution_key = tuple(int(value) for value in voxel_resolutions.tolist())
        if grid_frames is not None:
            resolution_key = (resolution_key, tuple(
                None if frame is None else (
                    tuple(frame['shape']), tuple(frame['origin']), float(frame['pitch'])
                ) for frame in grid_frames
            ))
        key = id(cond)
        entry = scope["spatial"].get(key)
        point_signature = (
            self._condition_input_cache_signature([
                None if sample is None else sample.get("point_cloud") for sample in cond
            ])
            if getattr(self, "spatial_pointnet", None) is not None else None
        )
        if point_signature is None and getattr(self, "spatial_pointnet", None) is not None:
            return self._build_spatial_cache(
                cond, batch_size, voxel_resolutions, dino_base,
                **({'grid_frames': grid_frames} if grid_frames is not None else {}),
            )
        if (
            entry is None
            or entry["source"] is not cond
            or entry["resolution_key"] != resolution_key
            or entry["dino_base"] is not dino_base
            or entry["point_signature"] != point_signature
        ):
            entry = self._build_spatial_cache(
                cond, batch_size, voxel_resolutions, dino_base,
                **({'grid_frames': grid_frames} if grid_frames is not None else {}),
            )
            entry["resolution_key"] = resolution_key
            entry["dino_base"] = dino_base
            entry["point_signature"] = point_signature
            scope["spatial"][key] = entry
        return entry

    @torch.no_grad()
    def warm_condition_cache(self, cond, latent_resolution, *, grid_frames=None):
        """Prepare unchanged condition caches before allocating large noisy fields."""
        if self.training or not hasattr(self, "_cache_scope"):
            raise ValueError("Condition warmup requires eval mode and an active kv_cache scope")
        self._get_semantic_cached(cond)
        if self.use_spatial_condition:
            dino = self._get_spatial_dino_cached(cond, len(cond))
            self._get_spatial_cached(cond, len(cond), latent_resolution, dino, grid_frames=grid_frames)

    # ------------------------------------------------------------------
    # Condition KV cache for inference
    # ------------------------------------------------------------------

    from contextlib import contextmanager

    @contextmanager
    def kv_cache(self, *, cache_cross_kv=True, semantic_batch_size=0):
        """Cache condition, context, and layout data lazily within this scope.

        Cache entries are selected from the actual arguments of each forward
        call. Stable semantic/context data is reused while resolution- or
        coordinate-dependent entries are rebuilt when their inputs change.
        Inputs created in inference_mode bypass version-dependent caches because
        their in-place mutations cannot be tracked.
        Set cache_cross_kv=False to retain encoded conditions but project K/V
        one trunk layer at a time, bounding memory without dropping tokens.
        A positive semantic_batch_size encodes independent condition samples in
        bounded groups during inference, retaining every view and token.

        Usage::

            # Without CFG:
            with model.kv_cache():
                result = sampler.sample(model, noise, cond=cond, ...)

            # With CFG:
            with model.kv_cache():
                result = sampler.sample(model, noise, cond=cond, neg_cond=neg_cond, ...)
        """
        if hasattr(self, "_cache_scope"):
            raise RuntimeError("nested kv_cache scopes are not supported")
        if not isinstance(semantic_batch_size, int) or semantic_batch_size < 0:
            raise ValueError("semantic_batch_size must be a nonnegative integer")
        if semantic_batch_size and self.training:
            raise ValueError("Batched semantic cache preparation is inference-only")
        self._cache_scope = {
            "cache_cross_kv": bool(cache_cross_kv),
            "semantic_batch_size": semantic_batch_size,
            "semantic": {},
            "spatial_dino": {},
            "spatial": {},
            "spatial_window": {},
            "context": None,
            "joint_layout": None,
            "trunk_rope": None,
        }
        try:
            yield self
        finally:
            del self._cache_scope

    @torch.no_grad()
    def _build_context_encoder_cache(
        self,
        context: sp.SparseTensor,
        batch_size: int,
        context_voxel_mod: Optional[torch.Tensor] = None,
        inference_chunk_size: int = 0,
    ) -> Dict[str, Any]:
        if not isinstance(context, sp.SparseTensor):
            raise ValueError("context must be a SparseTensor")
        if context.device != self.device:
            raise ValueError(
                f"context must be on model device {self.device}, got {context.device}"
            )
        if context.shape[0] != batch_size:
            raise ValueError(
                f"context batch size {context.shape[0]} does not match condition batch size {batch_size}"
            )
        if context_voxel_mod is None:
            zero_t = torch.zeros(1, device=context.device, dtype=torch.float32)
            _, context_t_emb_voxel = self.t_embedder(zero_t)
            context_voxel_mod = manual_cast(
                self.adaLN_modulation_voxel(context_t_emb_voxel), self.dtype,
            )
        context_mod_idx = torch.zeros(
            context.feats.shape[0], device=context.device, dtype=torch.long,
        )
        (context_state,) = self._encode_voxel_tokens(
            context, context_voxel_mod, context_mod_idx,
            inference_chunk_size=inference_chunk_size,
            include_voxel_mid=False,
        )
        return {
            "context_id": id(context),
            "trunk_state": context_state,
            "token_count": int(context.feats.shape[0]),
            "feats_signature": self._tensor_cache_signature(context.feats),
            "coords_signature": self._tensor_cache_signature(context.coords),
        }

    def _get_context_cached(
        self,
        context: sp.SparseTensor,
        context_voxel_mod: torch.Tensor,
        inference_chunk_size: int = 0,
    ) -> Tuple[torch.Tensor, bool]:
        scope = getattr(self, "_cache_scope", None)
        if scope is None or context.feats.is_inference() or context.coords.is_inference():
            context_mod_idx = torch.zeros(
                context.feats.shape[0], device=context.device, dtype=torch.long,
            )
            (context_state,) = self._encode_voxel_tokens(
                context, context_voxel_mod, context_mod_idx,
                inference_chunk_size=inference_chunk_size,
                include_voxel_mid=False,
            )
            return context_state, True
        cache = scope["context"]
        signatures_match = (
            cache is not None
            and cache["context_id"] == id(context)
            and cache["feats_signature"] == self._tensor_cache_signature(context.feats)
            and cache["coords_signature"] == self._tensor_cache_signature(context.coords)
        )
        if not signatures_match:
            cache = self._build_context_encoder_cache(
                context,
                context.shape[0],
                context_voxel_mod=context_voxel_mod,
                inference_chunk_size=inference_chunk_size,
            )
            scope["context"] = cache
            scope["joint_layout"] = None
            return cache["trunk_state"], True
        return cache["trunk_state"], False

    def forward(
        self,
        x: sp.SparseTensor,
        t: torch.Tensor,
        cond: List[Optional[ABCMapping[str, Any]]],
        return_intermediate: bool = False,
        context: Optional[sp.SparseTensor] = None,
        *,
        latent_resolution: Optional[Union[int, Sequence[int], torch.Tensor]] = None,
        grid_frame: Optional[Sequence[Optional[ABCMapping[str, Any]]]] = None,
        inference_voxel_chunk_size: int = 0,
        inference_offload_voxel_mid: bool = False,
        inference_offload_voxel_io: bool = False,
        inference_offload_trunk: bool = False,
        inference_trunk_chunk_size: int = 0,
    ) -> Union[sp.SparseTensor, Tuple[sp.SparseTensor, sp.SparseTensor]]:
        block_size = self.block_size
        inference_chunk_size = int(inference_voxel_chunk_size)
        inference_offload_mid = bool(inference_offload_voxel_mid)
        inference_offload_io = bool(inference_offload_voxel_io)
        inference_offload_trunk = bool(inference_offload_trunk)
        if inference_offload_trunk and (
                not inference_offload_io or int(inference_trunk_chunk_size) <= 0):
            raise ValueError('Trunk offload requires voxel I/O offload and positive trunk chunk size')
        if inference_offload_io:
            if self.training or torch.is_grad_enabled():
                raise ValueError('Voxel I/O offload requires eval and no_grad')
            if not inference_offload_mid or inference_chunk_size <= 0 or x.device.type != 'cpu':
                raise ValueError('Voxel I/O offload requires CPU input, mid offload and positive chunk size')
        if return_intermediate and self.c2s_proj_inter is None:
            raise ValueError(
                "return_intermediate=True requires VoxelFlowMMEncoderDecoderModel(internal_guidance_layer=...)."
            )

        # -------- sparse sequence layout --------
        batch_ids = x.batch_boardcast_map.to(self.device)
        cu_seqlens = x.cum_seqlen.to(device=self.device, dtype=torch.int32)
        n_per = [layout.stop - layout.start for layout in x.layout]
        max_seqlen = max(n_per)
        batch_size = x.shape[0]
        if len(cond) != batch_size:
            raise ValueError(
                f"cond batch size {len(cond)} does not match SparseTensor batch size {batch_size}"
            )
        self._validate_context(context, x, context_device=self.device if inference_offload_io else None)
        if t.shape != (batch_size,):
            raise ValueError(
                f"t must have shape [{batch_size}], got {tuple(t.shape)}"
            )

        # -------- timestep conditioning --------
        if context is None:
            timestep_values = t
            x_mod_idx = batch_ids
        else:
            timestep_values = torch.cat((
                torch.zeros(1, device=t.device, dtype=t.dtype),
                t,
            ))
            x_mod_idx = batch_ids + 1
        t_emb, t_emb_voxel = self.t_embedder(timestep_values)
        t_emb = self.adaLN_modulation_trunk(t_emb)
        t_emb_voxel = manual_cast(
            self.adaLN_modulation_voxel(t_emb_voxel), self.dtype,
        )
        t_emb = manual_cast(t_emb, self.dtype)

        # -------- independently cached conditioning --------
        semantic = self._get_semantic_cached(cond)
        cond_feats = semantic["cond_feats"]
        cross_kv_cache = semantic["cross_kv"]
        cond_cu = semantic["cond_cu"]
        cond_max = semantic["cond_max"]
        if self.use_spatial_condition:
            spatial_dino = self._get_spatial_dino_cached(cond, batch_size)
            spatial = self._get_spatial_cached(
                cond,
                batch_size,
                latent_resolution,
                spatial_dino,
                grid_frames=grid_frame,
            )
        else:
            spatial = {
                "spatial_feats": None,
                "spatial_positions": None,
                "spatial_cross_kv": None,
                "spatial_cu": None,
                "spatial_max": 0,
                "spatial_rope": None,
                "flops_calc_params": {
                    "spatial_per": [0] * batch_size,
                    "spatial_dino_tokens": 0,
                    "raw_point_cloud_points": 0,
                    "point_cloud_voxels": 0,
                },
            }
        spatial_feats = spatial["spatial_feats"]
        spatial_positions = spatial["spatial_positions"]
        spatial_cross_kv_cache = spatial["spatial_cross_kv"]
        spatial_cu = spatial["spatial_cu"]
        spatial_max = spatial["spatial_max"]
        spatial_cond_rope_phases = spatial["spatial_rope"]

        # -------- voxel encoder --------
        if inference_offload_mid and inference_chunk_size <= 0:
            raise ValueError('Voxel mid offload requires positive inference chunk size')
        voxel_mid, h = self._encode_voxel_tokens(
            x, t_emb_voxel, x_mod_idx, inference_chunk_size=inference_chunk_size,
            inference_offload_mid=inference_offload_mid,
            inference_offload_trunk=inference_offload_trunk,
        )
        if context is None:
            trunk_coords = x.coords[:, 1:].to(self.device)
            trunk_mod_idx = x_mod_idx
            query_indices = None
        else:
            context_h, _ = self._get_context_cached(
                context, t_emb_voxel[:1],
                inference_chunk_size=inference_chunk_size,
            )
            joint_layout = self._get_joint_layout_cached(
                x, x_mod_idx, context,
            )
            h = self._pack_joint_trunk_states(
                h, context_h.to(h.device), joint_layout["layout_pairs"],
            )
            trunk_coords = joint_layout["trunk_coords"]
            trunk_mod_idx = joint_layout["trunk_mod_idx"]
            query_indices = joint_layout["query_indices"]
            cu_seqlens = joint_layout["cu_seqlens"]
            max_seqlen = joint_layout["max_seqlen"]

        rope_phases_trunk = self._get_trunk_rope_cached(
            x,
            trunk_coords,
            context=context,
        )
        spatial_window_layouts: Tuple[WindowCrossAttentionLayout, ...] = ()
        if self.use_spatial_condition and self.spatial_window_size is not None:
            if spatial_positions is None or spatial_cu is None:
                raise RuntimeError("spatial window attention requires spatial positions and layout")
            spatial_window_layouts = self._get_spatial_window_layouts_cached(
                x,
                context,
                cond,
                trunk_coords,
                cu_seqlens,
                spatial_positions,
                spatial_cu,
            )

        # -------- sparse trunk decoder --------
        trunk_chunk_size = int(inference_trunk_chunk_size)
        if trunk_chunk_size < 0:
            raise ValueError("inference_trunk_chunk_size must be nonnegative")
        h_inter = None
        for block_index, block in enumerate(self.blocks, start=1):
            block_kv = cross_kv_cache[block_index - 1] if cross_kv_cache is not None else None
            spatial_block_kv = spatial_cross_kv_cache[block_index - 1] if spatial_cross_kv_cache is not None and self.use_spatial_condition else None
            h = block(
                h,
                t_emb,
                cu_seqlens,
                max_seqlen,
                rope_phases_trunk,
                cond_feats,
                cond_cu,
                cond_max,
                cross_kv=block_kv,
                spatial_cond_feats=spatial_feats,
                spatial_cond_cu_seqlens=spatial_cu,
                spatial_cond_max_seqlen=spatial_max,
                spatial_cond_rope_phases=spatial_cond_rope_phases,
                spatial_cross_kv=spatial_block_kv,
                spatial_window_layout=(
                    spatial_window_layouts[(block_index - 1) % len(spatial_window_layouts)]
                    if spatial_window_layouts else None
                ),
                mod_idx=trunk_mod_idx,
                **({"inference_chunk_size": trunk_chunk_size} if trunk_chunk_size else {}),
                **({"inference_offload": True} if inference_offload_trunk else {}),
            )
            if return_intermediate and block_index == self.internal_guidance_layer:
                h_inter = h if query_indices is None else h[query_indices.to(h.device)]

        if query_indices is not None:
            h = h[query_indices.to(h.device)]

        # -------- voxel decoder --------
        def decode_from_trunk(trunk_feats: torch.Tensor, c2s_proj: nn.Linear) -> sp.SparseTensor:
            def decode(trunk, middle, indices):
                trunk = trunk.to(self.device)
                mod_dim = self.voxel_mod_mult * self.voxel_channels
                mod_spatial = c2s_proj(trunk).reshape(len(trunk), 64, mod_dim)
                decoder_mod = mod_spatial + t_emb_voxel[indices, None]
                d = middle.to(trunk.device) if inference_offload_mid else middle
                for block in self.dec_blocks:
                    d = block(d, decoder_mod)
                d = manual_cast(d, self.dtype)
                d = self.out_layer(d)
                return d.reshape(len(trunk), block_size * block_size * block_size * self.out_channels)
            out_feats = self._inference_token_chunks(
                decode, (trunk_feats, voxel_mid, x_mod_idx), inference_chunk_size,
                output_devices=('cpu',) if inference_offload_io else None,
            )
            return x.replace(out_feats)

        out = decode_from_trunk(h, self.c2s_proj)
        if return_intermediate:
            if h_inter is None:
                raise RuntimeError(f"internal guidance layer {self.internal_guidance_layer} was not reached.")
            result = (out, decode_from_trunk(h_inter, self.c2s_proj_inter))
        else:
            result = out
        return result
