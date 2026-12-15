from typing import *
from abc import ABC, abstractmethod
import torch


def _chunked_prediction_op(operation, values, chunk_size, *, execution_device=None):
    """Apply pointwise arithmetic without full-sized temporaries or input mutation."""
    if torch.is_grad_enabled() or chunk_size < 1:
        raise ValueError("Chunked prediction arithmetic requires no_grad and a positive chunk size")
    features = []
    for value in values:
        if value is None or isinstance(value, torch.Tensor):
            features.append(value)
        elif isinstance(getattr(value, "feats", None), torch.Tensor) and callable(getattr(value, "replace", None)):
            features.append(value.feats)
        else:
            raise TypeError(f"Unsupported prediction type: {type(value)!r}")
    reference = features[0]
    if reference is None or reference.ndim == 0:
        raise ValueError("Chunked predictions require a leading token/batch dimension")
    if any(value is not None and value.shape != reference.shape for value in features):
        raise ValueError("Chunked predictions must have matching feature shapes")
    outputs = None
    for start in range(0, max(1, len(reference)), chunk_size):
        chunks = tuple(None if value is None else value[start:start + chunk_size].to(
            execution_device or value.device) for value in features)
        parts = operation(*chunks)
        if outputs is None:
            aliases = [next((i for i, value in enumerate(chunks) if part is value), None) for part in parts]
            outputs = [
                values[alias] if alias is not None else (
                    torch.empty_like(reference, dtype=part.dtype) if isinstance(values[0], torch.Tensor)
                    else values[0].replace(torch.empty_like(reference, dtype=part.dtype)))
                for part, alias in zip(parts, aliases)
            ]
        for output, part, alias in zip(outputs, parts, aliases):
            if alias is None:
                destination = output if isinstance(output, torch.Tensor) else output.feats
                destination[start:start + chunk_size] = part
    return tuple(outputs)


class Sampler(ABC):
    """
    A base class for samplers.
    """

    @abstractmethod
    def sample(
        self,
        model,
        **kwargs
    ):
        """
        Sample from a model.
        """
        pass
