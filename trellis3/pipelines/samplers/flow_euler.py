from typing import *
import torch
import numpy as np
from tqdm import tqdm
from easydict import EasyDict as edict
from .base import Sampler, _chunked_prediction_op
from .classifier_free_guidance_mixin import ClassifierFreeGuidanceSamplerMixin
from .guidance_interval_mixin import GuidanceIntervalSamplerMixin


class FlowEulerSampler(Sampler):
    """
    Generate samples from a flow-matching model using Euler sampling.

    Args:
        sigma_min: The minimum scale of noise in flow.
        pointwise_chunk_size: Bound no-grad CFG/IG, hypersphere and Euler arithmetic
            by token/batch rows; zero retains eager arithmetic. Model evaluation,
            and global guidance rescaling are not chunked.
        offload_state_to_cpu: Keep states/predictions on CPU, running all model
            and pointwise arithmetic on model.device. Requires chunking, zero
            guidance rescale, no_grad, and no hypersphere projection.
    """
    def __init__(
        self,
        sigma_min: float,
        pred_type: str = 'v',
        *,
        pointwise_chunk_size: int = 0,
        offload_state_to_cpu: bool = False,
    ):
        if not isinstance(pointwise_chunk_size, int) or pointwise_chunk_size < 0:
            raise ValueError("pointwise_chunk_size must be a nonnegative integer")
        if offload_state_to_cpu and not pointwise_chunk_size:
            raise ValueError("CPU state offload requires pointwise_chunk_size > 0")
        self.sigma_min = sigma_min
        self.pred_type = pred_type
        self.pointwise_chunk_size = pointwise_chunk_size
        self.offload_state_to_cpu = offload_state_to_cpu

    def _eps_to_xstart(self, x_t, t, eps):
        assert x_t.shape == eps.shape
        return (x_t - (self.sigma_min + (1 - self.sigma_min) * t) * eps) / (1 - t)

    def _xstart_to_eps(self, x_t, t, x_0):
        assert x_t.shape == x_0.shape
        return (x_t - (1 - t) * x_0) / (self.sigma_min + (1 - self.sigma_min) * t)

    def _v_to_xstart_eps(self, x_t, t, v):
        assert x_t.shape == v.shape
        eps = (1 - t) * v + x_t
        x_0 = (1 - self.sigma_min) * x_t - (self.sigma_min + (1 - self.sigma_min) * t) * v
        return x_0, eps

    def _v_to_xstart(self, x_t, t, v):
        return (1 - self.sigma_min) * x_t - (self.sigma_min + (1 - self.sigma_min) * t) * v

    def _xstart_to_v(self, x_t, t, x_0):
        return ((1 - self.sigma_min) * x_t - x_0) / (self.sigma_min + (1 - self.sigma_min) * t)

    @staticmethod
    def _normalization_tensors(normalization, device: torch.device, dtype: torch.dtype):
        if normalization is None:
            return None, None
        if isinstance(normalization, dict):
            mean, std = normalization.get('mean', None), normalization.get('std', None)
        else:
            mean, std = normalization
        if mean is None or std is None:
            return None, None
        mean = torch.as_tensor(mean, device=device, dtype=dtype)
        std = torch.as_tensor(std, device=device, dtype=dtype)
        return mean, std

    @classmethod
    def _reshape_normalization(cls, vectors: torch.Tensor, normalization, batch_ids: Optional[torch.Tensor] = None):
        mean, std = cls._normalization_tensors(normalization, vectors.device, vectors.dtype)
        if mean is None:
            return None, None

        channels = vectors.shape[-1]
        if mean.numel() == channels and std.numel() == channels:
            shape = [1] * (vectors.ndim - 1) + [channels]
            return mean.reshape(shape), std.reshape(shape)

        if batch_ids is not None and mean.ndim == 2 and std.ndim == 2 and mean.shape[-1] == channels:
            shape = [vectors.shape[0]] + [1] * (vectors.ndim - 2) + [channels]
            return mean[batch_ids].reshape(shape), std[batch_ids].reshape(shape)

        if mean.ndim == 2 and std.ndim == 2 and mean.shape[0] == vectors.shape[0] and mean.shape[-1] == channels:
            shape = [vectors.shape[0]] + [1] * (vectors.ndim - 2) + [channels]
            return mean.reshape(shape), std.reshape(shape)

        raise ValueError(
            f"Normalization shape mean={tuple(mean.shape)}, std={tuple(std.shape)} "
            f"is incompatible with x_0 vectors {tuple(vectors.shape)}."
        )

    @classmethod
    def _project_vectors_to_unit_sphere(
        cls,
        vectors: torch.Tensor,
        normalization=None,
        batch_ids: Optional[torch.Tensor] = None,
        radius: float = 1.0,
    ) -> torch.Tensor:
        radius = float(radius)
        if radius <= 0:
            raise ValueError("hypersphere radius must be positive")
        mean, std = cls._reshape_normalization(vectors, normalization, batch_ids=batch_ids)
        if mean is not None:
            vectors = vectors * std + mean

        norm = vectors.float().norm(dim=-1, keepdim=True)
        vectors = vectors / (norm / radius).clamp_min(1.0).to(vectors.dtype)

        if mean is not None:
            vectors = (vectors - mean) / std
        return vectors

    @classmethod
    def _project_feats_to_unit_sphere(
        cls,
        feats: torch.Tensor,
        channels: Optional[int] = None,
        normalization=None,
        batch_ids: Optional[torch.Tensor] = None,
        radius: float = 1.0,
    ) -> torch.Tensor:
        input_shape = feats.shape
        if channels is not None:
            channels = int(channels)
        elif normalization is not None:
            mean, _std = cls._normalization_tensors(normalization, feats.device, feats.dtype)
            if mean is not None and mean.shape[-1] > 0:
                channels = int(mean.shape[-1])
        if (
            channels is not None
            and channels > 0
            and feats.shape[-1] % channels == 0
            and (feats.shape[-1] == channels or feats.ndim == 2)
        ):
            vectors = feats.reshape(*input_shape[:-1], -1, channels)
            return cls._project_vectors_to_unit_sphere(
                vectors, normalization, batch_ids=batch_ids, radius=radius,
            ).reshape(input_shape)

        if channels is not None and channels > 0 and feats.ndim >= 2 and feats.shape[1] == channels and feats.shape[-1] != channels:
            vectors = feats.movedim(1, -1)
            projected = cls._project_vectors_to_unit_sphere(
                vectors, normalization, batch_ids=batch_ids, radius=radius,
            )
            return projected.movedim(-1, 1).reshape(input_shape)

        return cls._project_vectors_to_unit_sphere(
            feats, normalization, batch_ids=batch_ids, radius=radius,
        ).reshape(input_shape)

    def _project_x0_to_unit_sphere(
        self, x_0, model=None, normalization=None, radius: float = 1.0,
    ):
        channels = getattr(model, 'out_channels', None)
        feats = getattr(x_0, 'feats', None)
        if isinstance(feats, torch.Tensor) and hasattr(x_0, 'replace'):
            batch_ids = getattr(x_0, 'batch_boardcast_map', None)
            return x_0.replace(self._project_feats_to_unit_sphere(
                feats, channels, normalization, batch_ids=batch_ids, radius=radius,
            ))
        if isinstance(x_0, torch.Tensor):
            return self._project_feats_to_unit_sphere(
                x_0, channels, normalization, radius=radius,
            )
        raise TypeError(f"Unsupported x_0 type for hypersphere projection: {type(x_0)!r}")

    @staticmethod
    def _split_internal_prediction(pred):
        if isinstance(pred, (tuple, list)):
            if len(pred) != 2:
                raise ValueError(f'Expected (final, intermediate) prediction pair, got {len(pred)} entries.')
            return pred[0], pred[1]
        if isinstance(pred, dict):
            final = pred.get('final', pred.get('pred', pred.get('output', None)))
            intermediate = pred.get('intermediate', pred.get('inter', None))
            if final is None or intermediate is None:
                raise ValueError("Internal guidance prediction dict must contain final and intermediate outputs.")
            return final, intermediate
        raise ValueError(
            'Internal guidance requires the model to return (final, intermediate). '
            'Set internal_guidance_layer in the denoiser config.'
        )

    def _convert_model_prediction(self, pred, x_t, t):
        if self.pred_type == 'x_0':
            pred_x_0 = pred
            pred_v = self._xstart_to_v(x_t=x_t, t=t, x_0=pred_x_0)
            pred_eps = self._xstart_to_eps(x_t=x_t, t=t, x_0=pred_x_0)
        elif self.pred_type == 'eps':
            pred_eps = pred
            pred_x_0 = self._eps_to_xstart(x_t=x_t, t=t, eps=pred_eps)
            pred_v = self._xstart_to_v(x_t=x_t, t=t, x_0=pred_x_0)
        elif self.pred_type == 'v':
            pred_v = pred
            pred_x_0, pred_eps = self._v_to_xstart_eps(x_t=x_t, t=t, v=pred_v)
        else:
            raise ValueError(f"Unknown pred_type: {self.pred_type}")
        return pred_x_0, pred_eps, pred_v

    def _inference_model(
        self,
        model,
        x_t,
        t,
        cond=None,
        internal_guidance_strength: float = 1.0,
        internal_guidance_interval: Tuple[float, float] = (0.0, 1.0),
        return_internal_guidance_components: bool = False,
        **kwargs,
    ):
        offload_voxel_io = bool(kwargs.get('inference_offload_voxel_io', False))
        if offload_voxel_io and not self.offload_state_to_cpu:
            raise ValueError("Voxel I/O offload requires CPU sampler state")
        if self.offload_state_to_cpu:
            if torch.is_grad_enabled():
                raise ValueError("CPU state offload requires no_grad")
            x_t = x_t.cpu() if offload_voxel_io else x_t.to(model.device)
        t_value = float(t)
        t_tensor = torch.tensor([1000 * t_value] * x_t.shape[0],
                                device=model.device if offload_voxel_io else x_t.device,
                                dtype=torch.float32)
        use_internal_guidance = (
            internal_guidance_strength != 1
            and internal_guidance_interval[0] <= t_value <= internal_guidance_interval[1]
        )
        model_kwargs = dict(kwargs)
        if use_internal_guidance:
            model_kwargs['return_intermediate'] = True
        pred = model(x_t, t_tensor, cond, **model_kwargs)
        if not use_internal_guidance:
            return pred.cpu().float() if self.offload_state_to_cpu else pred.float()

        pred_final, pred_inter = self._split_internal_prediction(pred)
        if self.offload_state_to_cpu:
            pred_final, pred_inter = pred_final.cpu().float(), pred_inter.cpu().float()
            if return_internal_guidance_components:
                return pred_final, pred_inter
            guided, = _chunked_prediction_op(
                lambda final, inter: (inter + internal_guidance_strength * (final - inter),),
                (pred_final, pred_inter), self.pointwise_chunk_size, execution_device=model.device)
            return guided
        if return_internal_guidance_components:
            return pred_final.float(), pred_inter.float()
        guided = (
            pred_inter.float()
            + internal_guidance_strength
            * (
                pred_final.float()
                - pred_inter.float()
            )
        )
        return guided

    def _get_model_prediction(
        self,
        model,
        x_t,
        t,
        cond=None,
        use_hypersphere: bool = False,
        hypersphere_normalization=None,
        hypersphere_radius: float = 1.0,
        **kwargs,
    ):
        if self.offload_state_to_cpu and use_hypersphere:
            raise ValueError("CPU state offload does not support hypersphere projection")
        pred = self._inference_model(model, x_t, t, cond, **kwargs)
        if self.offload_state_to_cpu:
            return _chunked_prediction_op(
                lambda prediction, current: self._convert_model_prediction(prediction, current, t),
                (pred, x_t), self.pointwise_chunk_size, execution_device=model.device)
        pred_x_0, pred_eps, pred_v = self._convert_model_prediction(pred, x_t, t)
        if use_hypersphere:
            pred_x_0 = self._project_x0_to_unit_sphere(
                pred_x_0,
                model,
                hypersphere_normalization,
                radius=hypersphere_radius,
            )
            pred_eps = self._xstart_to_eps(x_t=x_t, t=t, x_0=pred_x_0)
            pred_v = self._xstart_to_v(x_t=x_t, t=t, x_0=pred_x_0)
        return pred_x_0, pred_eps, pred_v

    @torch.no_grad()
    def sample_once(
        self,
        model,
        x_t,
        t: float,
        t_prev: float,
        cond: Optional[Any] = None,
        use_hypersphere: bool = False,
        hypersphere_normalization=None,
        hypersphere_radius: float = 1.0,
        **kwargs
    ):
        """
        Sample x_{t-1} from the model using Euler method.

        Args:
            model: The model to sample from.
            x_t: The [N x C x ...] tensor of noisy inputs at time t.
            t: The current timestep.
            t_prev: The previous timestep.
            cond: conditional information.
            **kwargs: Additional arguments for model inference.

        Returns:
            a dict containing the following
            - 'pred_x_prev': x_{t-1}.
            - 'pred_x_0': a prediction of x_0.
        """
        if self.offload_state_to_cpu and use_hypersphere:
            raise ValueError("CPU state offload does not support hypersphere projection")
        if self.pointwise_chunk_size:
            pred = self._inference_model(model, x_t, t, cond, **kwargs)
            batch_ids, offset = None, 0
            if use_hypersphere:
                batch_ids = getattr(x_t, "batch_boardcast_map", None)
                if batch_ids is None:
                    features = getattr(x_t, "feats", x_t)
                    batch_ids = torch.arange(len(features), device=features.device)

            def advance(prediction, current):
                nonlocal offset
                pred_x_0, _, pred_v = self._convert_model_prediction(prediction, current, t)
                if use_hypersphere:
                    pred_x_0 = self._project_feats_to_unit_sphere(
                        pred_x_0, getattr(model, "out_channels", None), hypersphere_normalization,
                        batch_ids=batch_ids[offset:offset + len(current)], radius=hypersphere_radius)
                    pred_v = self._xstart_to_v(x_t=current, t=t, x_0=pred_x_0)
                    offset += len(current)
                return current - (t - t_prev) * pred_v, pred_x_0

            pred_x_prev, pred_x_0 = _chunked_prediction_op(
                advance, (pred, x_t), self.pointwise_chunk_size,
                execution_device=model.device if self.offload_state_to_cpu else None)
            return edict({"pred_x_prev": pred_x_prev, "pred_x_0": pred_x_0})
        pred_x_0, pred_eps, pred_v = self._get_model_prediction(
            model, x_t, t, cond, use_hypersphere=use_hypersphere,
            hypersphere_normalization=hypersphere_normalization,
            hypersphere_radius=hypersphere_radius, **kwargs)
        del pred_eps
        pred_x_prev = x_t - (t - t_prev) * pred_v
        return edict({"pred_x_prev": pred_x_prev, "pred_x_0": pred_x_0})

    @torch.no_grad()
    def sample(
        self,
        model,
        noise,
        cond: Optional[Any] = None,
        steps: int = 50,
        rescale_t: float = 1.0,
        save_history: bool = True,
        verbose: bool = True,
        tqdm_desc: str = "Sampling",
        **kwargs
    ):
        """
        Generate samples from the model using Euler method.

        Args:
            model: The model to sample from.
            noise: The initial noise tensor or a zero-argument factory that creates it.
            cond: conditional information.
            steps: The number of steps to sample.
            rescale_t: The rescale factor for t.
            save_history: Whether to retain every predicted x_t and x_0.
            verbose: If True, show a progress bar.
            tqdm_desc: A customized tqdm desc.
            **kwargs: Additional arguments for model_inference.

        Returns:
            a dict containing the following
            - 'samples': the model samples.
            - 'pred_x_t': a list of prediction of x_t.
            - 'pred_x_0': a list of prediction of x_0.
        """
        sample = noise() if callable(noise) else noise
        if self.offload_state_to_cpu:
            sample = sample.cpu()
        t_seq = np.linspace(1, 0, steps + 1)
        t_seq = rescale_t * t_seq / (1 + (rescale_t - 1) * t_seq)
        t_seq = t_seq.tolist()
        t_pairs = list((t_seq[i], t_seq[i + 1]) for i in range(steps))
        ret = edict({"samples": None, "pred_x_t": [], "pred_x_0": []})
        for t, t_prev in tqdm(t_pairs, desc=tqdm_desc, disable=not verbose):
            out = self.sample_once(model, sample, t, t_prev, cond, **kwargs)
            next_sample = out.pred_x_prev
            if save_history:
                ret.pred_x_t.append(out.pred_x_prev)
                ret.pred_x_0.append(out.pred_x_0)
            del out
            sample = next_sample
            del next_sample
        if kwargs.get('use_hypersphere', False):
            sample = self._project_x0_to_unit_sphere(
                sample,
                model,
                kwargs.get('hypersphere_normalization', None),
                radius=kwargs.get('hypersphere_radius', 1.0),
            )
            if ret.pred_x_t:
                ret.pred_x_t[-1] = sample
        ret.samples = sample
        return ret


class FlowEulerCfgSampler(ClassifierFreeGuidanceSamplerMixin, FlowEulerSampler):
    """
    Generate samples from a flow-matching model using Euler sampling with classifier-free guidance.
    """
    @torch.no_grad()
    def sample(
        self,
        model,
        noise,
        cond,
        neg_cond,
        steps: int = 50,
        rescale_t: float = 1.0,
        guidance_strength: float = 3.0,
        use_hypersphere: bool = False,
        hypersphere_normalization=None,
        verbose: bool = True,
        **kwargs
    ):
        """
        Generate samples from the model using Euler method.

        Args:
            model: The model to sample from.
            noise: The initial noise tensor or a zero-argument factory that creates it.
            cond: conditional information.
            neg_cond: negative conditional information.
            steps: The number of steps to sample.
            rescale_t: The rescale factor for t.
            guidance_strength: The strength of classifier-free guidance.
            use_hypersphere: If True, project each predicted x_0 feature vector to the configured radius after guidance.
            hypersphere_radius: Maximum feature-vector norm after projection.
            hypersphere_normalization: Optional {'mean', 'std'} used to project in unnormalized feature space.
            verbose: If True, show a progress bar.
            **kwargs: Additional arguments for model_inference.

        Returns:
            a dict containing the following
            - 'samples': the model samples.
            - 'pred_x_t': a list of prediction of x_t.
            - 'pred_x_0': a list of prediction of x_0.
        """
        return super().sample(
            model=model,
            noise=noise,
            cond=cond,
            steps=steps,
            rescale_t=rescale_t,
            neg_cond=neg_cond,
            guidance_strength=guidance_strength,
            use_hypersphere=use_hypersphere,
            hypersphere_normalization=hypersphere_normalization,
            verbose=verbose,
            **kwargs,
        )


class FlowEulerGuidanceIntervalSampler(GuidanceIntervalSamplerMixin, ClassifierFreeGuidanceSamplerMixin, FlowEulerSampler):
    """
    Generate samples from a flow-matching model using Euler sampling with classifier-free guidance and interval.
    """
    @torch.no_grad()
    def sample(
        self,
        model,
        noise,
        cond,
        neg_cond,
        steps: int = 50,
        rescale_t: float = 1.0,
        guidance_strength: float = 3.0,
        guidance_interval: Tuple[float, float] = (0.0, 1.0),
        use_hypersphere: bool = False,
        hypersphere_normalization=None,
        verbose: bool = True,
        **kwargs
    ):
        """
        Generate samples from the model using Euler method.

        Args:
            model: The model to sample from.
            noise: The initial noise tensor or a zero-argument factory that creates it.
            cond: conditional information.
            neg_cond: negative conditional information.
            steps: The number of steps to sample.
            rescale_t: The rescale factor for t.
            guidance_strength: The strength of classifier-free guidance.
            guidance_interval: The interval for classifier-free guidance.
            use_hypersphere: If True, project each predicted x_0 feature vector to the configured radius after guidance.
            hypersphere_radius: Maximum feature-vector norm after projection.
            hypersphere_normalization: Optional {'mean', 'std'} used to project in unnormalized feature space.
            verbose: If True, show a progress bar.
            **kwargs: Additional arguments for model_inference.

        Returns:
            a dict containing the following
            - 'samples': the model samples.
            - 'pred_x_t': a list of prediction of x_t.
            - 'pred_x_0': a list of prediction of x_0.
        """
        return super().sample(
            model=model,
            noise=noise,
            cond=cond,
            steps=steps,
            rescale_t=rescale_t,
            neg_cond=neg_cond,
            guidance_strength=guidance_strength,
            guidance_interval=guidance_interval,
            use_hypersphere=use_hypersphere,
            hypersphere_normalization=hypersphere_normalization,
            verbose=verbose,
            **kwargs,
        )
