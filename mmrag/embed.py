"""CLIP encoder: maps text and images into one shared, L2-normalized embedding space."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

from mmrag import config


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _features(out) -> torch.Tensor:
    # transformers>=5 returns a ModelOutput whose pooler_output is the projected embedding;
    # older versions return the tensor directly.
    return out if isinstance(out, torch.Tensor) else out.pooler_output


class ClipEncoder:
    def __init__(self, model_name: str = config.CLIP_MODEL, device: str | None = None):
        self.device = device or pick_device()
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.dim = self.model.config.projection_dim

    @torch.no_grad()
    def encode_text(self, texts: list[str], batch_size: int = 256, progress: bool = False) -> np.ndarray:
        chunks = []
        for i in tqdm(range(0, len(texts), batch_size), disable=not progress, desc="text"):
            inputs = self.processor(
                text=texts[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=77
            ).to(self.device)
            chunks.append(self._normalize(_features(self.model.get_text_features(**inputs))))
        return np.concatenate(chunks) if chunks else np.zeros((0, self.dim), np.float32)

    @torch.no_grad()
    def encode_images(self, images: list, batch_size: int = 64, progress: bool = False) -> np.ndarray:
        """`images` may be PIL images or file paths."""
        chunks = []
        for i in tqdm(range(0, len(images), batch_size), disable=not progress, desc="images"):
            batch = [Image.open(x).convert("RGB") if not isinstance(x, Image.Image) else x.convert("RGB")
                     for x in images[i : i + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            chunks.append(self._normalize(_features(self.model.get_image_features(**inputs))))
        return np.concatenate(chunks) if chunks else np.zeros((0, self.dim), np.float32)

    def _normalize(self, feats: torch.Tensor) -> np.ndarray:
        assert feats.shape[-1] == self.dim, f"expected projected {self.dim}-d features, got {tuple(feats.shape)}"
        feats = torch.nn.functional.normalize(feats.float(), dim=-1)
        return feats.cpu().numpy().astype(np.float32)


@lru_cache(maxsize=1)
def get_encoder() -> ClipEncoder:
    return ClipEncoder()
