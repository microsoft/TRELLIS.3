from functools import lru_cache
from typing import Any

import torch
import torch.nn as nn


@lru_cache(maxsize=1)
def _mix_precision_modules():
    return (
        nn.Conv1d,
        nn.Conv2d,
        nn.Conv3d,
        nn.ConvTranspose1d,
        nn.ConvTranspose2d,
        nn.ConvTranspose3d,
        nn.Linear,
    )


def _should_convert(module: nn.Module) -> bool:
    return isinstance(module, _mix_precision_modules()) and not getattr(module, 'disable_mix_precision', False)


def convert_module_to(module: nn.Module, dtype: torch.dtype) -> None:
    if _should_convert(module):
        for param in module.parameters():
            param.data = param.data.to(dtype)


def manual_cast(tensor: Any, dtype: torch.dtype):
    if not torch.is_autocast_enabled():
        return tensor.type(dtype)
    return tensor


def str_to_dtype(dtype_str: str) -> torch.dtype:
    return {
        'f16': torch.float16,
        'fp16': torch.float16,
        'float16': torch.float16,
        'bf16': torch.bfloat16,
        'bfloat16': torch.bfloat16,
        'f32': torch.float32,
        'fp32': torch.float32,
        'float32': torch.float32,
    }[dtype_str]