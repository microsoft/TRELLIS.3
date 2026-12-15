"""Inference adapter using the same CPU preprocessing and encoders as training."""

from contextlib import contextmanager
import threading

import torch


class MultimodalConditioner:
    def __init__(self, config, device, prompt_template, offload):
        from ..conditioning.extractor import (
            MultimodalFeatureExtractor, MultimodalFeaturePreprocessor,
        )

        self.preprocessor = MultimodalFeaturePreprocessor(
            **config["dataset"]["args"].get("preprocessor", {})
        )
        args = dict(config["preprocessor"]["args"]["feature_extractor"])
        args.update(compile=False, compile_mllm=False, compile_dino=False, freeze=True)
        self.extractor = MultimodalFeatureExtractor(**args).eval()
        self.device = torch.device(device)
        self.prompt_template = prompt_template
        self.offload = bool(offload)
        self._lock = threading.RLock()

    @contextmanager
    def encoding_session(self):
        with self._lock:
            offload = self.offload
            self.offload = False
            try:
                yield self
            finally:
                self.offload = offload
                if offload:
                    self.extractor.to("cpu")

    @torch.no_grad()
    def encode(self, images, prompt, *, latent_resolution, prompt_template=None,
               preserve_image_aspect=False):
        from ..conditioning.extractor import encode_conditions
        from ..conditioning.spatial import select_dino_image_size
        from ..utils.image_utils import rectangular_image_size

        sample = {
            "sequences": [
                *({"type": "image", "image": image.detach().cpu()} for image in images),
                {"type": "text", "text": str(prompt)},
            ],
            "mllm_prompt_template": prompt_template or self.prompt_template,
            "latent_resolution": int(latent_resolution),
        }
        if preserve_image_aspect:
            size = (
                select_dino_image_size(latent_resolution)
                if self.preprocessor.dino_dynamic_resolution
                else self.preprocessor.dino.dino_image_size
            )
            sample["dino_image_sizes"] = [
                rectangular_image_size(image.shape[-2:][::-1], size)[::-1]
                for image in images
            ]
            sample["dino_resize_only"] = True
        with self._lock:
            self.extractor.to(self.device)
            try:
                inputs = self.preprocessor.preprocess([sample])
                return encode_conditions(
                    self.extractor, inputs, self.device, condition_states=["semantic_only"]
                )
            finally:
                if self.offload:
                    self.extractor.to("cpu")
