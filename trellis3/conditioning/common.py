"""Shared encoder math, layer selection and compilation."""
from typing import Any, Callable, Optional, Sequence, Tuple

import numpy as np
import torch


DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rotary_pos_emb(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    query_states = (query_states * cos) + (_rotate_half(query_states) * sin)
    key_states = (key_states * cos) + (_rotate_half(key_states) * sin)
    return query_states, key_states


def _select_late_evenly_spaced_layers(
    depth: int,
    num_layers: int,
    layer_indices: Optional[Sequence[int]] = None,
) -> Tuple[int, ...]:
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")
    if layer_indices is not None:
        normalized_indices = []
        for raw_index in layer_indices:
            index = int(raw_index)
            if index < 0:
                index += depth
            if index < 0 or index >= depth:
                raise ValueError(f"layer index {raw_index} is outside model depth {depth}")
            normalized_indices.append(index)
        if not normalized_indices:
            raise ValueError("layer_indices must not be empty")
        return tuple(normalized_indices)
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if num_layers >= depth:
        return tuple(range(depth))
    return tuple(int(np.ceil(depth * (index + 1) / num_layers)) - 1 for index in range(num_layers))


def _compile_feature_function(
    fn: Callable[..., Any],
    compile_mode: str,
    *,
    dynamic: Optional[bool] = None,
) -> Callable[..., Any]:
    torch._dynamo.config.capture_scalar_outputs = True
    torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint = True
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
    if hasattr(torch._dynamo.config, "allow_unspec_int_on_nn_module"):
        torch._dynamo.config.allow_unspec_int_on_nn_module = True
    return torch.compile(fn, mode=compile_mode, fullgraph=False, dynamic=dynamic)
