"""Shared attention backend selection and packed kernels."""

from .backend import BACKENDS, normalize_backend, resolve_backend, transformers_backend
from .varlen import varlen_attention

__all__ = ["BACKENDS", "normalize_backend", "resolve_backend", "transformers_backend", "varlen_attention"]
