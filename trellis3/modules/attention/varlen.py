"""Packed self/cross attention over [tokens, heads, channels] tensors."""

from typing import Optional, Sequence

import torch
import torch.nn.functional as F

from .backend import flash_module, resolve_backend
from .fa4 import flash_attn_4_varlen, flash_attn_4_varlen_forward


def _empty_attention(q, k, v):
    # Keep every projection in the graph, including ranks with no active keys.
    dependency = q.reshape(-1)[:0].sum() + k.reshape(-1)[:0].sum() + v.reshape(-1)[:0].sum()
    return q.new_zeros((*q.shape[:-1], v.shape[-1])) + dependency


def varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    *,
    cu_seqlens_kv: Optional[torch.Tensor] = None,
    max_seqlen_kv: Optional[int] = None,
    backend: str = "auto",
    causal: bool = False,
    softmax_scale: Optional[float] = None,
    dropout_p: float = 0.0,
    lengths: Optional[Sequence[int]] = None,
    kv_lengths: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Use bottom-right causal alignment, matching FlashAttention for unequal lengths.

    CPU length tuples avoid a device synchronization in the SDPA reference path.
    FA3/4 do not support nonzero dropout. FA4 uses a forward-only opaque operator
    for frozen inference and a separate differentiable operator for training.
    """
    if cu_seqlens_kv is None:
        cu_seqlens_kv = cu_seqlens
    if max_seqlen_kv is None:
        max_seqlen_kv = max_seqlen
    if len(cu_seqlens) != len(cu_seqlens_kv):
        raise ValueError("Query and key/value sequence counts must match")
    if not 0 <= dropout_p <= 1:
        raise ValueError("dropout_p must be between zero and one")
    if q.shape[0] == 0 or k.shape[0] == 0:
        return _empty_attention(q, k, v)
    backend = resolve_backend(backend, q.device, dtype=q.dtype)
    if backend == "sdpa":
        if lengths is None:
            lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        if kv_lengths is None:
            kv_lengths = lengths if cu_seqlens_kv is cu_seqlens else (
                cu_seqlens_kv[1:] - cu_seqlens_kv[:-1]
            ).tolist()
        if (len(lengths) != len(cu_seqlens) - 1 or len(kv_lengths) != len(lengths)
                or any(n < 0 for n in (*lengths, *kv_lengths))
                or sum(lengths) != len(q) or sum(kv_lengths) != len(k) or len(k) != len(v)):
            raise ValueError("Packed lengths must cover the query and key/value tensors")
        outputs = []
        q_start = kv_start = 0
        for q_len, kv_len in zip(lengths, kv_lengths):
            queries = q[q_start:q_start + q_len]
            keys, values = k[kv_start:kv_start + kv_len], v[kv_start:kv_start + kv_len]
            if not q_len or not kv_len:
                output = _empty_attention(queries, keys, values)
            else:
                mask = None
                if causal and q_len != kv_len:
                    mask = torch.arange(kv_len, device=q.device)[None, :] <= (
                        torch.arange(q_len, device=q.device)[:, None] + kv_len - q_len
                    )
                # Gated projections may be unaligned even when a singleton
                # slice is contiguous. Own the storage, not merely the strides.
                output = F.scaled_dot_product_attention(
                    queries.transpose(0, 1).unsqueeze(0).clone(memory_format=torch.contiguous_format),
                    keys.transpose(0, 1).unsqueeze(0).clone(memory_format=torch.contiguous_format),
                    values.transpose(0, 1).unsqueeze(0).clone(memory_format=torch.contiguous_format),
                    attn_mask=mask, is_causal=causal and mask is None,
                    dropout_p=dropout_p, scale=softmax_scale,
                    enable_gqa=q.shape[1] != k.shape[1],
                ).squeeze(0).transpose(0, 1)
            outputs.append(output)
            q_start += q_len
            kv_start += kv_len
        return torch.cat(outputs)
    if backend in {"flash_attn_3", "flash_attn_4"} and dropout_p:
        raise ValueError(f"{backend} does not support nonzero dropout; select sdpa or flash_attn_2")
    if backend == "flash_attn_2":
        # Replace the model's former QKV/KV packing with aligned separate tensors.
        q, k, v = (
            tensor.clone(memory_format=torch.contiguous_format) if len(tensor) == 1 else tensor.contiguous()
            for tensor in (q, k, v)
        )
    args = (q, k, v, cu_seqlens, cu_seqlens_kv, max_seqlen, max_seqlen_kv)
    kwargs = {"softmax_scale": softmax_scale, "causal": causal}
    if backend == "flash_attn_4":
        if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
            return flash_attn_4_varlen(*args, **kwargs)
        scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
        return flash_attn_4_varlen_forward(*args, float(scale), causal)
    if backend == "flash_attn_2":
        kwargs["dropout_p"] = dropout_p
    output = flash_module(backend).flash_attn_varlen_func(*args, **kwargs)
    return output[0] if isinstance(output, tuple) else output
