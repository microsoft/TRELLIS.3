"""RMBG-2.0 matting with CPU offload between requests."""

import os

import torch
from torchvision import transforms


class RMBG2:
    def __init__(self, device):
        self.device = device
        self.model = None
        self.transform = transforms.Compose([
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def __call__(self, image):
        if self.model is None:
            from transformers import AutoModelForImageSegmentation

            self.model = AutoModelForImageSegmentation.from_pretrained(
                os.environ.get("RMBG_MODEL_PATH", "briaai/RMBG-2.0"), trust_remote_code=True
            ).eval()
        self.model.to(self.device)
        inputs = self.transform(image).unsqueeze(0).to(self.device)
        matte = self.model(inputs)[-1][0, 0].sigmoid().cpu()
        result = image.copy()
        result.putalpha(transforms.functional.to_pil_image(matte).resize(image.size))
        return result

    def offload(self):
        if self.model is not None:
            self.model.cpu()
