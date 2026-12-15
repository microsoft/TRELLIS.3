from typing import *
import torch
from .base import _chunked_prediction_op


class ClassifierFreeGuidanceSamplerMixin:
    """
    A mixin class for samplers that apply classifier-free guidance.
    """

    def _rescale_prediction(self, x_t, t, pred_pos, pred_cfg, guidance_rescale):
        x_0_pos = self._convert_model_prediction(pred_pos, x_t, t)[0]
        x_0_cfg = self._convert_model_prediction(pred_cfg, x_t, t)[0]
        std_pos = x_0_pos.std(dim=list(range(1, x_0_pos.ndim)), keepdim=True)
        std_cfg = x_0_cfg.std(dim=list(range(1, x_0_cfg.ndim)), keepdim=True)
        x_0_rescaled = x_0_cfg * (std_pos / std_cfg)
        x_0 = guidance_rescale * x_0_rescaled + (1 - guidance_rescale) * x_0_cfg
        if self.pred_type == 'x_0':
            return x_0
        if self.pred_type == 'eps':
            return self._xstart_to_eps(x_t=x_t, t=t, x_0=x_0)
        if self.pred_type == 'v':
            return self._xstart_to_v(x_t, t, x_0)
        raise ValueError(f"Unknown pred_type: {self.pred_type}")

    def _inference_model(self, model, x_t, t, cond, neg_cond, guidance_strength, guidance_rescale=0.0, **kwargs):
        offload = getattr(self, "offload_state_to_cpu", False)
        if offload and guidance_rescale:
            raise ValueError("CPU state offload requires guidance_rescale=0")
        internal_guidance_strength = kwargs.get('internal_guidance_strength', 1.0)
        pos_kwargs = dict(kwargs)
        pos_kwargs['return_internal_guidance_components'] = True
        neg_kwargs = dict(kwargs)
        neg_kwargs['internal_guidance_strength'] = 1.0

        pred_pos_output = super()._inference_model(
            model, x_t, t, cond, **pos_kwargs
        )
        if isinstance(pred_pos_output, tuple):
            pred_pos, pred_pos_intermediate = pred_pos_output
        else:
            pred_pos = pred_pos_output
            pred_pos_intermediate = None
        pred_neg = None
        if guidance_strength != 1:
            pred_neg = super()._inference_model(
                model, x_t, t, neg_cond, **neg_kwargs
            )

        def combine(positive, negative, intermediate):
            pred = (positive if guidance_strength == 1 else
                    guidance_strength * positive + (1 - guidance_strength) * negative)
            if intermediate is not None:
                pred = pred + (internal_guidance_strength - 1) * (positive - intermediate)
            return (pred,)

        chunk_size = getattr(self, "pointwise_chunk_size", 0)
        values = (pred_pos, pred_neg, pred_pos_intermediate)
        if chunk_size and not torch.is_grad_enabled():
            pred, = _chunked_prediction_op(
                combine, values, chunk_size, execution_device=model.device if offload else None)
        else:
            pred, = combine(*values)

        # Rescale the final prediction after CFG and internal guidance.
        if guidance_rescale > 0:
            pred = self._rescale_prediction(x_t, t, pred_pos, pred, guidance_rescale)

        return pred
