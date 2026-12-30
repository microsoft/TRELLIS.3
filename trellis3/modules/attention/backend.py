"""Backend names and cached, device-aware availability checks."""

from functools import lru_cache
import importlib
from typing import Optional

import torch


BACKENDS = ("sdpa", "flash_attn_2", "flash_attn_3", "flash_attn_4", "auto")
_ALIASES = {
    "flash_attn": "flash_attn_2",
    **{f"flash_attention_{version}": f"flash_attn_{version}" for version in (2, 3, 4)},
}
_MODULES = {
    "flash_attn_2": "flash_attn",
    "flash_attn_3": "flash_attn_interface",
    "flash_attn_4": "flash_attn.cute",
}


def normalize_backend(backend: Optional[str]) -> str:
    backend = "auto" if backend is None else _ALIASES.get(backend, backend)
    if backend not in BACKENDS:
        raise ValueError(f"Unknown attention backend {backend!r}; expected one of {BACKENDS}")
    return backend


@lru_cache(maxsize=None)
def flash_module(backend: str):
    module = importlib.import_module(_MODULES[backend])
    if not callable(getattr(module, "flash_attn_varlen_func", None)):
        raise ImportError(f"{_MODULES[backend]} does not provide flash_attn_varlen_func")
    return module


@lru_cache(maxsize=None)
def _resolve_cuda_backend(backend: str, index: int, dtype: Optional[torch.dtype]) -> str:
    major, minor = torch.cuda.get_device_capability(index)
    preferred = ("flash_attn_3", "flash_attn_4", "flash_attn_2") if major == 9 else (
        "flash_attn_4", "flash_attn_2",
    )
    candidates = preferred if backend == "auto" else (backend,)
    for candidate in candidates:
        compatible = (
            (candidate == "flash_attn_2" and major >= 8)
            or (candidate == "flash_attn_3" and major == 9)
            or (candidate == "flash_attn_4" and major >= 9)
        )
        if not compatible:
            if backend == "auto":
                continue
            raise RuntimeError(f"{candidate} is incompatible with CUDA capability {major}.{minor}")
        if dtype is not None and dtype not in (torch.float16, torch.bfloat16):
            if backend == "auto":
                return "sdpa"
            raise ValueError(f"{candidate} requires fp16 or bf16, got {dtype}")
        try:
            flash_module(candidate)
        except (ImportError, OSError) as error:
            if backend == "auto":
                continue
            raise RuntimeError(
                f"{candidate} is unavailable; install its compatible package or select sdpa"
            ) from error
        return candidate
    return "sdpa"


def resolve_backend(
    backend: Optional[str], device=None, *, dtype: Optional[torch.dtype] = None,
) -> str:
    """Explicit selections fail early; auto falls back through installed kernels to SDPA."""
    backend = normalize_backend(backend)
    if backend == "sdpa":
        return backend
    device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type != "cuda" or not torch.cuda.is_available():
        if backend == "auto":
            return "sdpa"
        raise RuntimeError(f"{backend} requires CUDA; select sdpa on {device.type}")
    index = device.index if device.index is not None else torch.cuda.current_device()
    return _resolve_cuda_backend(backend, index, dtype)


def transformers_backend(backend: str) -> str:
    """Translate a resolved canonical name only at the Transformers load boundary."""
    backend = normalize_backend(backend)
    if backend == "auto":
        raise ValueError("Resolve auto before loading a Transformers model")
    return backend.replace("flash_attn_", "flash_attention_")
