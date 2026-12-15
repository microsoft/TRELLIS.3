"""Opaque FlashAttention-4 varlen forward and backward operators.

FA4's CuTeDSL implementation is intentionally kept behind ``torch.library``
custom-op boundaries.  Dynamo/AOTAutograd can trace the surrounding model while
Inductor treats both the attention forward and backward as opaque calls.

This wrapper targets the FA4 API pinned by the training image
(``flash-attn-4==4.0.0b19``).  Imports are lazy so CPU-only environments can
still import and inspect TRELLIS models.
"""

from typing import Optional, Tuple

import torch


@torch.library.custom_op("trellis3::fa4_varlen_forward", mutates_args=())
def flash_attn_4_varlen_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool,
) -> torch.Tensor:
    """Forward-only boundary for the frozen feature encoders."""
    from flash_attn.cute import flash_attn_varlen_func

    out = flash_attn_varlen_func(
        q, k, v, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
        softmax_scale=softmax_scale, causal=causal,
    )
    return out[0] if isinstance(out, tuple) else out


@flash_attn_4_varlen_forward.register_fake
def _flash_attn_4_varlen_forward_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool,
) -> torch.Tensor:
    return q.new_empty((*q.shape[:-1], v.shape[-1]))


@torch.library.custom_op("trellis3::flash_attn_4_varlen_fwd", mutates_args=())
def _flash_attn_4_varlen_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool,
    deterministic: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    from flash_attn.cute.interface import _flash_attn_fwd

    # QKV projection views can have a gapped token stride (especially gated
    # QKV). The pinned FA4 kernel is unstable for these layouts under compiled
    # checkpointing on B200. Materialize at the opaque boundary so Inductor
    # cannot elide the copies or substitute another strided layout.
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    out, lse, _probabilities, _row_max = _flash_attn_fwd(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=softmax_scale,
        causal=causal,
        softcap=0.0,
        num_splits=1,
        return_lse=True,
    )
    return out, lse


@_flash_attn_4_varlen_fwd.register_fake
def _flash_attn_4_varlen_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool,
    deterministic: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    del k, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k
    del softmax_scale, causal, deterministic
    out = q.new_empty((*q.shape[:-1], v.shape[-1]))
    lse = q.new_empty((q.shape[-2], q.shape[0]), dtype=torch.float32)
    return out, lse


@torch.library.custom_op("trellis3::flash_attn_4_varlen_bwd", mutates_args=())
def _flash_attn_4_varlen_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool,
    deterministic: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from flash_attn.cute.interface import _flash_attn_bwd

    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    return _flash_attn_bwd(
        q,
        k,
        v,
        out,
        dout,
        lse,
        softmax_scale=softmax_scale,
        causal=causal,
        softcap=0.0,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        deterministic=deterministic,
    )


@_flash_attn_4_varlen_bwd.register_fake
def _flash_attn_4_varlen_bwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool,
    deterministic: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del out, dout, lse, cu_seqlens_q, cu_seqlens_k
    del max_seqlen_q, max_seqlen_k, softmax_scale, causal, deterministic
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _setup_context(ctx, inputs, output) -> None:
    (
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        causal,
        deterministic,
    ) = inputs
    out, lse = output
    ctx.mark_non_differentiable(lse)
    ctx.save_for_backward(q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k)
    ctx.max_seqlen_q = max_seqlen_q
    ctx.max_seqlen_k = max_seqlen_k
    ctx.softmax_scale = softmax_scale
    ctx.causal = causal
    ctx.deterministic = deterministic


def _backward(ctx, dout: torch.Tensor, _dlse: torch.Tensor):
    q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k = ctx.saved_tensors
    if dout is None:
        dout = torch.zeros_like(out)
    dq, dk, dv = _flash_attn_4_varlen_bwd(
        q,
        k,
        v,
        out,
        dout,
        lse,
        cu_seqlens_q,
        cu_seqlens_k,
        ctx.max_seqlen_q,
        ctx.max_seqlen_k,
        ctx.softmax_scale,
        ctx.causal,
        ctx.deterministic,
    )
    return dq, dk, dv, None, None, None, None, None, None, None


_flash_attn_4_varlen_fwd.register_autograd(_backward, setup_context=_setup_context)


def flash_attn_4_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    deterministic: bool = False,
) -> torch.Tensor:
    """Run FA4 varlen attention behind opaque forward/backward boundaries."""
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5
    out, _lse = _flash_attn_4_varlen_fwd(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        float(softmax_scale),
        causal,
        deterministic,
    )
    return out


__all__ = ["flash_attn_4_varlen", "flash_attn_4_varlen_forward"]
